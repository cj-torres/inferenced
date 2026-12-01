"""Exercise the optional text worker with a real tokenizer and fixed synthetic features."""
import json
from types import SimpleNamespace

import pytest

pytest.importorskip('inferenced_recipe_text_embedding')
np = pytest.importorskip('numpy')
tokenizers = pytest.importorskip('tokenizers')
from inferenced_recipe_text_embedding.pipeline import TextEmbedding
from system_inference.appliance.recipes import RECIPES
from system_inference.protocol import Fault


def worker(tmp_path, kind):
    tokens = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', 'alpha', 'beta', 'gamma',
              'represent', 'this', 'sentence', 'for', 'searching', 'relevant', 'passages', ':']
    vocab = {token: index for index, token in enumerate(tokens)}
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordPiece(vocab=vocab, unk_token='[UNK]'))
    tokenizer.normalizer = tokenizers.normalizers.BertNormalizer(lowercase=True)
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.BertPreTokenizer()
    tokenizer.post_processor = tokenizers.processors.TemplateProcessing(
        single='[CLS] $A [SEP]', special_tokens=[('[CLS]', 2), ('[SEP]', 3)])
    tokenizer.save(str(tmp_path / 'tokenizer.json'))
    (tmp_path / 'tokenizer_config.json').write_text(json.dumps({
        'tokenizer_class': 'BertTokenizer', 'do_lower_case': True, 'pad_token': '[PAD]'}))
    pipeline = object.__new__(TextEmbedding)
    pipeline.root = tmp_path
    pipeline.model = {'recipe': kind + '.v1'}
    pipeline.settings = RECIPES[kind]['settings']
    pipeline.context = SimpleNamespace(transforms=[])
    pipeline.sessions = {'model': SimpleNamespace(session=SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name=name) for name in ('input_ids', 'attention_mask', 'token_type_ids')]))}
    pipeline.load_processor()

    def features(role, inputs):
        assert role == 'model'
        ids, mask = inputs['input_ids'], inputs['attention_mask']
        assert inputs['token_type_ids'].shape == ids.shape
        assert np.all(inputs['token_type_ids'] == 0)
        hidden = np.zeros((*ids.shape, pipeline.settings['dimension']), dtype=np.float32)
        # Every token sees its own ID plus a contribution from the whole sentence.
        hidden[:, :, 0] = ids + (ids * mask).sum(axis=1, keepdims=True) / 100
        hidden[:, :, 1] = 1
        hidden[mask == 0] = 1e4
        return {'last_hidden_state': hidden}

    pipeline.run = features
    return pipeline


def infer(pipeline, texts, purpose=None):
    request = {'task': 'embedding', 'input': {'items': [
        {'parts': [{'type': 'text', 'text': text}]} for text in texts]}}
    if purpose is not None:
        request['options'] = {'purpose': purpose}
    result = pipeline.process(request, {})
    assert result['dimension'] == pipeline.settings['dimension']
    vectors = np.asarray(result['vectors'])
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), np.ones(len(texts)), rtol=0, atol=1e-6)
    return vectors


def first_vector_components(ids, cls=False):
    first = (ids[0] if cls else np.mean(ids)) + sum(ids) / 100
    return np.array([first, 1]) / np.hypot(first, 1)


def test_mean_pool_masks_padding_and_preserves_order_across_batches(tmp_path):
    pipeline = worker(tmp_path, 'minilm-mean')
    texts = ['ALPHA', 'alpha beta gamma', '', 'beta', 'ALPHA']
    vectors = infer(pipeline, texts)
    assert vectors.shape == (5, 384)
    np.testing.assert_allclose(vectors[0, :2], first_vector_components([2, 4, 3]), atol=1e-6)
    np.testing.assert_allclose(vectors[1, :2], first_vector_components([2, 4, 5, 6, 3]), atol=1e-6)
    np.testing.assert_allclose(vectors[2, :2], first_vector_components([2, 3]), atol=1e-6)
    np.testing.assert_array_equal(vectors[0], vectors[4])
    np.testing.assert_array_equal(vectors[:, 2:], 0)
    np.testing.assert_array_equal(vectors, infer(pipeline, texts, 'document'))


def test_bge_cls_and_query_prefix_policy(tmp_path):
    pipeline = worker(tmp_path, 'bge-cls')
    query = infer(pipeline, ['alpha'])
    document = infer(pipeline, ['alpha'], 'document')
    np.testing.assert_allclose(query[0, :2], first_vector_components([2, *range(7, 15), 4, 3], cls=True), atol=1e-6)
    np.testing.assert_allclose(document[0, :2], first_vector_components([2, 4, 3], cls=True), atol=1e-6)
    assert [t['query_prefix_applied'] for t in pipeline.context.transforms] == [True, False]
    np.testing.assert_array_equal(query, infer(pipeline, ['alpha'], 'query'))


@pytest.mark.parametrize(('kind', 'limit'), [('minilm-mean', 256), ('bge-cls', 512)])
def test_mixed_batch_truncation_at_each_exact_limit(tmp_path, kind, limit):
    pipeline = worker(tmp_path, kind)
    text = 'alpha ' * (limit - 2)
    vectors = infer(pipeline, ['beta', text, text + 'gamma'], 'document')
    transform = pipeline.context.transforms[-1]
    assert transform['tokens'] == [3, limit, limit]
    assert transform['truncated'] == [False, False, True]
    np.testing.assert_array_equal(vectors[1], vectors[2])
    if kind == 'bge-cls':
        infer(pipeline, [text], 'query')
        assert pipeline.context.transforms[-1]['truncated'] == [True]


def test_rejects_multiple_text_parts(tmp_path):
    pipeline = worker(tmp_path, 'minilm-mean')
    duplicate = [{'type': 'text', 'text': 'alpha'}] * 2
    with pytest.raises(Fault) as failure:
        pipeline.process({'task': 'embedding', 'input': {'items': [{'parts': duplicate}]}}, {})
    assert failure.value.code == 'UNSUPPORTED_MODALITY'


def test_e5_uses_distinct_query_and_passage_prefixes(tmp_path):
    pipeline = worker(tmp_path, 'multilingual-e5-small')
    query = pipeline.prepare(['alpha'], 'query')
    document = pipeline.prepare(['alpha'], 'document')
    assert query['input_ids'].shape == document['input_ids'].shape == (1, 5)
    query_transform, document_transform = pipeline.context.transforms
    assert query_transform['query_prefix_applied'] and not query_transform['document_prefix_applied']
    assert document_transform['document_prefix_applied'] and not document_transform['query_prefix_applied']


def test_onnx_only_converter_uses_pinned_native_reference(tmp_path):
    from inferenced_recipe_text_embedding.reference import run

    result = tmp_path / 'vectors.json'
    run(SimpleNamespace(kind='xenova-minilm', source=tmp_path, output=result))
    reference = json.loads(result.read_text())
    assert reference['reference']['mode'] == 'frozen_native_reference'
    assert reference['reference']['repository'] == 'sentence-transformers/all-MiniLM-L6-v2'
    assert len(reference['cases']) == 7
    assert sum(len(case['vectors']) for case in reference['cases']) == 16


def test_causal_embedding_uses_last_token_with_left_padding(tmp_path):
    pipeline = worker(tmp_path, 'qwen3-embedding-06b')
    prepared = pipeline.prepare(['alpha', 'alpha beta gamma'], 'document')
    assert prepared['attention_mask'].tolist() == [[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]]
    vectors = infer(pipeline, ['alpha', 'alpha beta gamma'], 'document')
    for vector, ids in zip(vectors, ([2, 4, 3], [2, 4, 5, 6, 3]), strict=True):
        final = ids[-1] + sum(ids) / 100
        np.testing.assert_allclose(vector[:2], np.array([final, 1]) / np.hypot(final, 1), atol=1e-6)

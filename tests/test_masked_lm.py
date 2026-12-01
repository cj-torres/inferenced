import hashlib
import json

import pytest

from system_inference.appliance import masked_lm
from system_inference.appliance.io_contracts import describe_io
from system_inference.appliance.recipe_modules import pack_name
from system_inference.appliance.recipe_runtime import PACK_FOR_RECIPE
from system_inference.appliance.recipes import RECIPES
from system_inference.appliance.v4.planning import plan
from system_inference.appliance.validation import model_request
from system_inference.protocol import Fault


KIND = 'bert-base-uncased-mask'


def request(query, candidates):
    def item(value):
        return {'parts': [{'type': 'text', 'text': value}]}
    return {'task': 'scoring', 'input': {'query': item(query), 'candidates': list(map(item, candidates))}}


def model():
    spec = RECIPES[KIND]
    return {'recipe': spec['recipe'], 'task': 'scoring', 'contract': {'settings': spec['settings']}}


def test_discover_and_validate_masked_text():
    info = model()
    assert describe_io(info)['input_modalities'] == ['text']
    assert pack_name(info['recipe']) == PACK_FOR_RECIPE[info['recipe']] == 'masked_lm'
    assert model_request(request('The sky is [MASK].', ['blue']), info)['task'] == 'scoring'
    with pytest.raises(Fault, match='exactly one'):
        model_request(request('[MASK] is [MASK].', ['a']), info)
    bad = request('[MASK]', ['a'])
    bad['input']['candidates'][0]['parts'][0] = {'type': 'image', 'blob_id': 'b_0'}
    with pytest.raises(Fault, match='one text part'):
        model_request(bad, info)


def test_planner_binds_language_head_weights_and_tokenizer_bytes(tmp_path, monkeypatch):
    data = dict(zip(masked_lm.FILES, (b'{"architectures":["BertForMaskedLM"]}', b'tokenizer', b'config', b'weights')))
    assets = {}
    for name, content in data.items():
        path = tmp_path / name
        path.write_bytes(content)
        assets[name] = str(path)
    checkpoint = masked_lm.CHECKPOINTS[KIND]
    hashes = [hashlib.sha256(data[name]).hexdigest() for name in masked_lm.FILES]
    monkeypatch.setitem(masked_lm.CHECKPOINTS, KIND, checkpoint._replace(assets=dict(zip(masked_lm.FILES, hashes, strict=True))))
    entries = [{'source_key': 'main', 'file_id': name, 'path': name, 'encoded_bytes': len(content)}
               for name, content in data.items()]
    doc = {'sources': [{'source_key': 'main'}], 'files': entries}
    target = {'targets': ['cpu'], 'require_all_targets': True, 'task': 'scoring'}
    assert plan(doc, assets, target)['kind'] == KIND
    (tmp_path / 'tokenizer.json').write_bytes(b'changed')
    with pytest.raises(Fault, match='differ'):
        plan(doc, assets, target)


def test_contextual_candidates_and_full_vocabulary_softmax(tmp_path):
    np = pytest.importorskip('numpy')
    tokenizers = pytest.importorskip('tokenizers')
    pipeline_module = pytest.importorskip('inferenced_recipe_masked_lm.pipeline')
    from tokenizers import Tokenizer, models, pre_tokenizers
    from types import SimpleNamespace

    tokenizer = Tokenizer(models.WordLevel({'[UNK]':0,'[MASK]':1,'sky':2,'blue':3,'red':4}, unk_token='[UNK]'))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.add_special_tokens(['[MASK]', '[UNK]'])
    tokenizer.save(str(tmp_path / 'tokenizer.json'))
    worker = pipeline_module.MaskedLM.__new__(pipeline_module.MaskedLM)
    worker.model = model()
    worker.root = tmp_path
    worker.settings = {'mask': '[MASK]', 'max_input_tokens': 3, 'vocabulary_size': 5, 'pad_id': 0}
    worker.load_processor()
    worker.context = SimpleNamespace(transforms=[])
    def run(role, feeds):
        assert feeds['input_ids'].tolist() == [[2, 1, 0]]
        assert feeds['attention_mask'].tolist() == [[1, 1, 0]]
        assert feeds['position'].tolist() == [1]
        return {'mask_logits': np.zeros(5, dtype=np.float32)}
    worker.run = run
    result = worker.process(request('sky [MASK]', ['blue', 'red', 'blue']), {})
    assert result['scores'] == pytest.approx([0.2, 0.2, 0.2])
    for value in ('two tokens', 'unseen', '[MASK]'):
        with pytest.raises(Fault, match='one ordinary token'):
            worker.prepare('sky [MASK]', [value])
    with pytest.raises(Fault, match='token limit'):
        worker.prepare('sky sky sky [MASK]', ['blue'])


def test_mdeberta_uses_six_layer_generator_not_the_discriminator(tmp_path, monkeypatch):
    kind = masked_lm.GENERATOR
    profile = masked_lm.CHECKPOINTS[kind]
    data = {name: b'fixture' for name in profile.assets}
    data['config.json'] = b'{"model_type":"deberta-v2"}'
    digests = {name: hashlib.sha256(value).hexdigest() for name, value in data.items()}
    monkeypatch.setitem(masked_lm.CHECKPOINTS, kind, profile._replace(assets=digests))
    # The same upstream inventory also publishes the twelve-layer discriminator.
    data['pytorch_model.bin'] = b'unrelated discriminator'
    available = {}
    for name, contents in data.items():
        (tmp_path/name).write_bytes(contents)
        available[name] = str(tmp_path/name)
    doc = {'sources':[{'source_key':'main'}], 'files':[
        {'source_key':'main','file_id':name,'path':name,'encoded_bytes':len(value)}
        for name,value in data.items()]}
    result = plan(doc, available, {'task':'scoring','targets':['cpu'],'require_all_targets':True})
    assert result['kind'] == kind
    assert {row['path'] for row in result['files']} == set(digests)
    (tmp_path/masked_lm.GENERATOR_WEIGHT).write_bytes(data['pytorch_model.bin'])
    with pytest.raises(Fault, match='differ'):
        plan(doc, available, {'task':'scoring','targets':['cpu'],'require_all_targets':True})

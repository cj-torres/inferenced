"""Compute reference vectors from the native checkpoint using its published pooling."""
import json
from pathlib import Path
from system_inference.appliance.text_encoders import KINDS, PROFILES, check_weights, weight_file
from system_inference.registry import hash_file

from .cases import cases


def run(args):
    if args.kind == 'xenova-minilm':
        # This repository supplies only an ONNX graph. The frozen suite was
        # evaluated on the pinned original safetensors using the native engine.
        import gzip
        from importlib.resources import files
        fixture = files(__package__).joinpath('minilm-reference.json.gz')
        Path(args.output).write_bytes(gzip.decompress(fixture.read_bytes()))
        return
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer

    if args.kind not in KINDS:
        raise ValueError('Unsupported text-embedding reference')
    torch.set_num_threads(4)
    source = Path(args.source)
    if weight_file(args.kind) == 'pytorch_model.bin':
        # The publisher supplies a legacy state dictionary. Only this reviewed
        # digest reaches Torch's restricted weights-only loader.
        check_weights(args.kind, hash_file(source / 'pytorch_model.bin'))
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False,
                                              padding_side='left' if args.kind == 'qwen3-embedding-06b' else 'right')
    encoder = AutoModel.from_pretrained(
        source, local_files_only=True, trust_remote_code=False, weights_only=True,
        use_safetensors=weight_file(args.kind) == 'model.safetensors', dtype=torch.float32).eval()
    # The desktop profiles cap the native 8192-token encoders at 512. Contriever
    # exposes its 512-token limit through its BERT config and has no ST modules.
    if args.kind in ('arctic-large-v2', 'bge-m3-dense', 'granite-english-r2', 'gte-multilingual-base',
                     'nomic-embed-v15', 'contriever', 'qwen3-embedding-06b'):
        max_tokens = 512
    else:
        max_tokens = json.loads((source / 'sentence_bert_config.json').read_text())['max_seq_length']
    pooling = ({'pooling_mode_mean_tokens': True} if args.kind == 'contriever'
               else json.loads((source / '1_Pooling/config.json').read_text()))
    # Future reviewed checkpoints select one of these published retrieval policies
    # in their profile. The native reference implements the transforms independently.
    prompt_policy = PROFILES.get(args.kind, {}).get('reference_prompt_policy')
    results = []
    for name, purpose, texts in cases(max_tokens):
        prompted = texts
        if (prompt_policy == 'bge-retrieval' or args.kind in ('bge-cls', 'bge-base-en', 'bge-large-en')) and purpose == 'query':
            prompted = ['Represent this sentence for searching relevant passages: ' + text for text in texts]
        elif prompt_policy == 'e5-retrieval' or args.kind.startswith('multilingual-e5-'):
            prefix = 'query: ' if purpose == 'query' else 'passage: '
            prompted = [prefix + text for text in texts]
        elif args.kind == 'arctic-large-v2' and purpose == 'query':
            prompted = ['query: ' + text for text in texts]
        elif args.kind == 'nomic-embed-v15':
            prefix = 'search_query: ' if purpose == 'query' else 'search_document: '
            prompted = [prefix + text for text in texts]
        elif args.kind == 'qwen3-embedding-06b' and purpose == 'query':
            prompted = ['Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:' + text for text in texts]
        batch = tokenizer(prompted, return_tensors='pt', padding=True, truncation=True, max_length=max_tokens)
        full_ids = tokenizer(prompted, padding=False, truncation=False, verbose=False)['input_ids']
        with torch.inference_mode():
            hidden = encoder(**batch).last_hidden_state
            if pooling['pooling_mode_mean_tokens']:
                mask = batch.attention_mask.unsqueeze(-1).expand_as(hidden).float()
                pooled = torch.sum(hidden * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
            elif pooling['pooling_mode_cls_token']:
                pooled = hidden[:, 0]
            elif pooling.get('pooling_mode_lasttoken'):
                last = batch.attention_mask.shape[1] - 1 - batch.attention_mask.flip(1).argmax(1)
                pooled = hidden[torch.arange(len(texts)), last]
            else:
                raise ValueError('Unsupported reference pooling mode')
            if args.kind == 'nomic-embed-v15':
                pooled = torch.nn.functional.layer_norm(pooled, (pooled.shape[1],))
            vectors = pooled if args.kind == 'contriever' else torch.nn.functional.normalize(pooled, p=2, dim=1)
        results.append({
            'name': name, 'purpose': purpose, 'texts': texts, 'input_ids': batch.input_ids.tolist(),
            'attention_mask': batch.attention_mask.tolist(), 'truncated': [len(row) > max_tokens for row in full_ids],
            'vectors': vectors.tolist(),
        })
    result = {
        'kind': args.kind, 'cases': results,
        'reference': {'engine': 'transformers.AutoModel', 'torch': torch.__version__, 'transformers': transformers.__version__},
    }
    Path(args.output).write_text(json.dumps(result, allow_nan=False, separators=(',', ':')))
    print(json.dumps({'reference_complete': args.kind, 'cases': len(results)}), flush=True)


def freeze_minilm(source, output):
    """Reproduce the ONNX-only Xenova reference from the original native checkpoint."""
    import gzip
    import tempfile
    from types import SimpleNamespace
    from system_inference.appliance.source_receipt import verify_receipt

    receipt = verify_receipt(source)
    expected = ('sentence-transformers/all-MiniLM-L6-v2', '1110a243fdf4706b3f48f1d95db1a4f5529b4d41')
    if (receipt['repository'], receipt['revision']) != expected:
        raise ValueError('Expected the reviewed native all-MiniLM-L6-v2 source revision')
    weights = next(item for item in receipt['files'] if item['path'] == 'model.safetensors')
    check_weights('minilm-mean', weights['sha256'])
    with tempfile.TemporaryDirectory() as folder:
        native = Path(folder) / 'native.json'
        run(SimpleNamespace(kind='minilm-mean', source=source, output=native))
        fixture = json.loads(native.read_text())
    fixture['kind'] = 'xenova-minilm'
    fixture['reference'].update(repository=expected[0], revision=expected[1], weights_sha256=weights['sha256'],
                                model_class='BertModel', mode='frozen_native_reference')
    payload = json.dumps(fixture, allow_nan=False, separators=(',', ':')).encode()
    Path(output).write_bytes(gzip.compress(payload, mtime=0))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=freeze_minilm.__doc__)
    parser.add_argument('--source', required=True, type=Path, help='Verified original source with acquisition.json')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    freeze_minilm(args.source, args.output)

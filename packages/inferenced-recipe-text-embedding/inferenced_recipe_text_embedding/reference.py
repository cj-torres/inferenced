"""Compute reference vectors from the native checkpoint using its published pooling."""
import json
from pathlib import Path

from .cases import cases


def run(args):
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer

    if args.kind not in ('minilm-mean', 'bge-cls'):
        raise ValueError('Unsupported text-embedding reference')
    torch.set_num_threads(4)
    source = Path(args.source)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False)
    encoder = AutoModel.from_pretrained(
        source, local_files_only=True, trust_remote_code=False, dtype=torch.float32).eval()
    max_tokens = json.loads((source / 'sentence_bert_config.json').read_text())['max_seq_length']
    pooling = json.loads((source / '1_Pooling/config.json').read_text())
    results = []
    for name, purpose, texts in cases(max_tokens):
        prompted = texts
        if args.kind == 'bge-cls' and purpose == 'query':
            prompted = ['Represent this sentence for searching relevant passages: ' + text for text in texts]
        batch = tokenizer(prompted, return_tensors='pt', padding=True, truncation=True, max_length=max_tokens)
        full_ids = tokenizer(prompted, padding=False, truncation=False, verbose=False)['input_ids']
        with torch.inference_mode():
            hidden = encoder(**batch).last_hidden_state
            if pooling['pooling_mode_mean_tokens']:
                mask = batch.attention_mask.unsqueeze(-1).expand_as(hidden).float()
                pooled = torch.sum(hidden * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
            elif pooling['pooling_mode_cls_token']:
                pooled = hidden[:, 0]
            else:
                raise ValueError('Unsupported reference pooling mode')
            vectors = torch.nn.functional.normalize(pooled, p=2, dim=1)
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

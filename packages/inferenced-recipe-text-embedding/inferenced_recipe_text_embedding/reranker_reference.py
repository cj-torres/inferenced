"""Compute original classifier logits with the checkpoint's native Transformers pipeline."""
import json
from pathlib import Path

from .reranker_cases import cases


def run(args):
    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(3)
    tokenizer = AutoTokenizer.from_pretrained(args.source, trust_remote_code=False, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.source, torch_dtype=torch.float32,
                                                               trust_remote_code=False, local_files_only=True).eval()
    results = []
    with torch.inference_mode():
        for name, query, texts in cases():
            pairs = [(query, text) for text in texts]
            inputs = tokenizer(pairs, padding=True, truncation='longest_first', max_length=512, return_tensors='pt')
            full = tokenizer(pairs, truncation=False, verbose=False)['input_ids']
            results.append({'name': name, 'tokens': {k: v.tolist() for k, v in inputs.items()},
                            'truncated': [len(ids) > 512 for ids in full],
                            'scores':model(**inputs).logits[:, 0].tolist()})
    reference = {'engine':'transformers.AutoModelForSequenceClassification', 'transformers':transformers.__version__,
                 'torch':torch.__version__}
    Path(args.output).write_text(json.dumps({'kind':args.kind, 'reference':reference, 'cases':results}, allow_nan=False))

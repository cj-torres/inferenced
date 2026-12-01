"""Collect independent, unpadded native masked-language head results."""
import json
from pathlib import Path
from .cases import cases


def run(args):
    import torch
    import transformers
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    from system_inference.appliance.masked_lm import GENERATOR
    if args.kind == GENERATOR:
        from .deberta_generator import reference
        return reference(args)
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(args.source, local_files_only=True, trust_remote_code=False)
    model = AutoModelForMaskedLM.from_pretrained(args.source, dtype=torch.float32, local_files_only=True,
                                                 trust_remote_code=False).eval()
    rows = []
    for query, candidates in cases(tokenizer.mask_token):
        encoded = tokenizer(query, return_tensors='pt')
        ids = encoded.input_ids[0].tolist()
        index = ids.index(tokenizer.mask_token_id)
        targets = []
        for candidate in candidates:
            replacement = tokenizer(query.replace(tokenizer.mask_token, candidate)).input_ids
            if replacement[:index] != ids[:index] or replacement[index + 1:] != ids[index + 1:]:
                raise ValueError('Qualification candidate cannot replace one token')
            targets.append(replacement[index])
        with torch.inference_mode():
            probabilities = model(**encoded).logits[0, index].double().softmax(dim=-1)
        top = probabilities.topk(5).indices.tolist()
        rows.append({'input_ids': ids, 'index': index, 'candidate_ids': targets,
                     'top_ids': top, 'scores': probabilities[targets].tolist(), 'top_scores': probabilities[top].tolist()})
    result = {'kind': args.kind, 'cases': rows, 'reference': {'engine': 'transformers.AutoModelForMaskedLM',
              'torch': torch.__version__, 'transformers': transformers.__version__}}
    Path(args.output).write_text(json.dumps(result, allow_nan=False))

"""Reference single-clip fusion logits using the unmodified native model and processor."""
import json
from pathlib import Path

from .cases import cases, samples_for_comparison


def run(args):
    import torch
    import transformers
    from transformers import AutoTokenizer, ClapFeatureExtractor, ClapModel

    torch.set_num_threads(2)
    model = ClapModel.from_pretrained(args.source, local_files_only=True, dtype=torch.float32).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.source, local_files_only=True)
    extractor = ClapFeatureExtractor.from_pretrained(args.source, local_files_only=True)
    rows = []
    with torch.inference_mode():
        for samples, captions in cases():
            audio = extractor(samples, sampling_rate=48000, return_tensors='pt')
            text = tokenizer(list(captions), padding='max_length', max_length=77, return_tensors='pt')
            logits = model(**audio, **text).logits_per_audio
            rows.append({'scores': logits[0].tolist(), 'ids': text.input_ids.tolist(),
                         'features': samples_for_comparison(audio.input_features)})
    Path(args.output).write_text(json.dumps({'kind': args.kind, 'cases': rows, 'reference': {
        'engine': 'transformers.ClapModel.logits_per_audio', 'torch': torch.__version__,
        'transformers': transformers.__version__,
    }}, allow_nan=False))

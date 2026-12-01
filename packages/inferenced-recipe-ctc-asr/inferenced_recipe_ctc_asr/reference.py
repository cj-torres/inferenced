"""Independent native preprocessing, full CTC network and official tokenizer decoding."""
import json
from pathlib import Path

from system_inference.appliance import ctc_asr
from system_inference.appliance.source_receipt import verify_receipt
from .cases import cases, sample_logits


def run(args):
    import torch
    import transformers
    from transformers import Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

    receipt = verify_receipt(Path(args.source))
    ctc_asr.check_files(args.kind, {f['path']: f['sha256'] for f in receipt['files']})
    torch.set_num_threads(2)
    model = Wav2Vec2ForCTC.from_pretrained(args.source, local_files_only=True, weights_only=True,
                                            use_safetensors=False, dtype=torch.float32).eval()
    tokenizer = Wav2Vec2CTCTokenizer.from_pretrained(args.source, local_files_only=True)
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(args.source, local_files_only=True)
    rows = {}
    with torch.inference_mode():
        for name, samples in cases(ctc_asr.PROFILES[args.kind]['language'], args.fixtures).items():
            batch = extractor(samples, sampling_rate=16000, return_tensors='pt')
            logits = model(**batch).logits[0].numpy()
            ids = logits.argmax(axis=-1).tolist()
            rows[name] = {'ids': ids, 'sampled_logits': sample_logits(logits).tolist(),
                          'text': tokenizer.decode(ids, clean_up_tokenization_spaces=False),
                          'features': batch.input_values[0,::139].tolist()}
    Path(args.output).write_text(json.dumps({'kind':args.kind, 'cases':rows, 'reference':{
        'engine':'transformers.Wav2Vec2ForCTC and Wav2Vec2CTCTokenizer', 'torch':torch.__version__,
        'transformers':transformers.__version__}}, ensure_ascii=False, allow_nan=False))

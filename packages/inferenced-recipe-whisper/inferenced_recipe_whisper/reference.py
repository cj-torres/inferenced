"""Compute independent reference outputs from the original checkpoint."""
import json
from pathlib import Path

from . import fixture_directory


def run(args):
    from system_inference.appliance.whisper_models import CT2
    if args.kind == CT2:
        from .ct2_reference import run as original_reference
        return original_reference(args)
    import torch
    from transformers import WhisperForConditionalGeneration, AutoTokenizer, WhisperFeatureExtractor

    torch.set_num_threads(4)
    source, fixtures = Path(args.source), fixture_directory(args.fixtures)
    import soundfile as sf
    model=WhisperForConditionalGeneration.from_pretrained(source,local_files_only=True,trust_remote_code=False,dtype=torch.float32).eval()
    tokenizer=AutoTokenizer.from_pretrained(source,local_files_only=True,trust_remote_code=False)
    processor=WhisperFeatureExtractor.from_pretrained(source,local_files_only=True)
    cases=json.loads((fixtures/'whisper-cases.json').read_text())
    results=[]
    for case in cases:
        samples,sr=sf.read(fixtures/case['audio'],dtype='float32')
        prepared=processor(samples,sampling_rate=sr,return_tensors='pt',return_attention_mask=True)
        with torch.inference_mode():
            tokens=model.generate(**prepared,language=case.get('language'),task='transcribe',return_timestamps=case.get('timestamps',False),do_sample=False,max_new_tokens=256)
        results.append({**case,'tokens':tokens.tolist(),'text':tokenizer.batch_decode(tokens,skip_special_tokens=True)[0],
                       'features':prepared['input_features'].numpy().tolist()})
    data={'kind':'whisper','cases':results}
    import transformers
    data['reference']={'torch':torch.__version__,'transformers':transformers.__version__,'source':str(args.source)}
    Path(args.output).write_text(json.dumps(data,allow_nan=False,separators=(',',':')))
    print(json.dumps({'reference_complete':args.kind,'cases':len(data['cases'])}),flush=True)

"""Independent source-checkpoint fixtures; run only in the reference environment.

This utility intentionally uses original Transformers networks. It is never
imported by serving workers or used as an inference fallback.
"""
import argparse
import json
from pathlib import Path
import numpy as np


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('kind',choices=['siglip2','siglip2-pillow','whisper'])
    p.add_argument('--source',required=True)
    p.add_argument('--fixtures',required=True)
    p.add_argument('--output',required=True)
    args=p.parse_args(argv)
    import torch
    torch.set_num_threads(4)
    from transformers import AutoModel,AutoTokenizer,AutoImageProcessor,WhisperForConditionalGeneration,WhisperFeatureExtractor
    source=Path(args.source);fixtures=Path(args.fixtures)
    if args.kind in ('siglip2', 'siglip2-pillow'):
        from PIL import Image
        model=AutoModel.from_pretrained(source,local_files_only=True,trust_remote_code=False,dtype=torch.float32).eval()
        tokenizer=AutoTokenizer.from_pretrained(source,local_files_only=True,trust_remote_code=False)
        backend = {'backend': 'pil'} if args.kind == 'siglip2-pillow' else {}
        processor=AutoImageProcessor.from_pretrained(source,local_files_only=True,trust_remote_code=False,**backend)
        if backend and processor.backend != 'pil':
            raise ValueError('The reference environment requires the SigLIP Pillow backend')
        cases=json.loads((fixtures/'siglip-cases.json').read_text())
        results=[]
        for case in cases:
            images=[Image.open(fixtures/name).convert('RGB') for name in case['images']]
            inputs={**tokenizer(case['texts'],padding='max_length',max_length=64,return_tensors='pt'),**processor(images=images,return_tensors='pt')}
            inputs.pop('attention_mask',None)
            with torch.inference_mode():output=model(**inputs)
            results.append({**case,'input_ids':inputs['input_ids'].tolist(),'pixel_values':inputs['pixel_values'].tolist(),
                'text_embeds':output.text_embeds.float().numpy().tolist(),'image_embeds':output.image_embeds.float().numpy().tolist(),
                'logits_per_text':output.logits_per_text.float().numpy().tolist()})
        data={'kind':args.kind,'cases':results}
    else:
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
    data['reference']={'torch':torch.__version__,'transformers':transformers.__version__,'source':str(source)}
    Path(args.output).write_text(json.dumps(data,allow_nan=False,separators=(',',':')))
    print(json.dumps({'reference_complete':args.kind,'cases':len(results)}),flush=True)


if __name__=='__main__':main()

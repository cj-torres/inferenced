"""Compute independent reference outputs from the original checkpoint."""
import json
from pathlib import Path


def run(args):
    import torch
    from transformers import AutoModel, AutoTokenizer, AutoImageProcessor

    torch.set_num_threads(4)
    source, fixtures = Path(args.source), Path(args.fixtures)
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
    import transformers
    data['reference']={'torch':torch.__version__,'transformers':transformers.__version__,'source':str(args.source)}
    Path(args.output).write_text(json.dumps(data,allow_nan=False,separators=(',',':')))
    print(json.dumps({'reference_complete':args.kind,'cases':len(data['cases'])}),flush=True)

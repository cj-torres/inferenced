"""Compare the source models' logits or normalized CLS representations on RGB inputs."""
import json
from pathlib import Path
from .image_export import load


def run(args):
    import torch,transformers
    from transformers import AutoImageProcessor
    from PIL import Image
    torch.set_num_threads(3)
    fixtures=Path(args.fixtures)
    _,model=load(args.kind,Path(args.source))
    processor=AutoImageProcessor.from_pretrained(args.source,local_files_only=True,trust_remote_code=False,backend='pil')
    if processor.backend!='pil':
        raise ValueError('Vision reference requires the Pillow backend')
    names=['red.png','green.png','blue.png']
    samples=[Image.open(fixtures/name).convert('RGB') for name in names]
    features=processor(images=samples,return_tensors='pt')['pixel_values']
    with torch.inference_mode():
        result=model(pixel_values=features)
        expected=result.logits if args.kind=='vit-imagenet' else torch.nn.functional.normalize(result.pooler_output,dim=-1)
    record={'kind':args.kind,'images':names,'pixels':features.tolist(),'features':expected.tolist(),
            'reference':{'engine':type(model).__name__,'processor':type(processor).__name__,
                         'torch':torch.__version__,'transformers':transformers.__version__}}
    Path(args.output).write_text(json.dumps(record,allow_nan=False,separators=(',',':')))

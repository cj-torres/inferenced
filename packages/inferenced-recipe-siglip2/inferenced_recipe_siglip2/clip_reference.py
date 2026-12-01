"""Native CLIPModel and official Pillow processor reference outputs."""
import json
from pathlib import Path

from .clip_source import load


def run(args):
    import torch, transformers
    from PIL import Image
    from transformers import AutoImageProcessor, AutoTokenizer

    source=Path(args.source); fixtures=Path(args.fixtures)
    torch.set_num_threads(3)
    _,model=load(args.kind,source)
    tokenizer=AutoTokenizer.from_pretrained(str(source),local_files_only=True,trust_remote_code=False)
    processor=AutoImageProcessor.from_pretrained(str(source),local_files_only=True,trust_remote_code=False,backend='pil')
    if processor.backend!='pil':
        raise ValueError('CLIP reference needs the official Pillow backend')
    texts=['a red rectangle','a blue rectangle','a green rectangle','', 'Un rectangle rouge.', '一个蓝色的矩形。']
    names=['red.png','blue.png','green.png']
    images=[Image.open(fixtures/n).convert('RGB') for n in names]
    tokens=tokenizer(texts,padding='max_length',max_length=77,return_tensors='pt')
    pixels=processor(images=images,return_tensors='pt')['pixel_values']
    with torch.inference_mode():
        values=model(input_ids=tokens['input_ids'],attention_mask=tokens['attention_mask'],pixel_values=pixels)
    result={'kind':args.kind,'texts':texts,'images':names,'tokens':tokens['input_ids'].tolist(),'pixels':pixels.tolist(),
            'image_embeddings':values.image_embeds.tolist(),'text_embeddings':values.text_embeds.tolist(),
            'scores':values.logits_per_image.tolist(),'reference':{'engine':'transformers.CLIPModel',
            'processor':type(processor).__name__,'torch':torch.__version__,'transformers':transformers.__version__}}
    Path(args.output).write_text(json.dumps(result,allow_nan=False,separators=(',',':')))

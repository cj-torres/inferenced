"""CLIP text and image preprocessing, projected embeddings and pair scores."""
import json
import numpy as np
from PIL import Image
from tokenizers import Tokenizer

from system_inference.appliance import media
from system_inference.appliance.pipelines import Pipeline
from system_inference.protocol import Fault
from .image_processing import pixels


class Clip(Pipeline):
    def load_processor(self):
        cfg=json.loads((self.root/'preprocessor_config.json').read_text())
        self.edge=cfg['size']
        self.crop=cfg['crop_size']
        self.mean=np.asarray(cfg['image_mean'],dtype=np.float32)
        self.std=np.asarray(cfg['image_std'],dtype=np.float32)
        self.tokenizer=Tokenizer.from_file(str(self.root/'tokenizer.json'))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.pad=self.tokenizer.token_to_id('<|endoftext|>')
        if self.pad is None or self.edge!=224 or self.crop!=224 or cfg['resample']!=int(Image.Resampling.BICUBIC):
            raise Fault('PROFILE_MISMATCH', 'Unexpected CLIP processor configuration')

    def tokens(self,text):
        ids=self.tokenizer.encode(text).ids
        if len(ids)>self.settings['max_tokens']:
            raise Fault('TOKEN_LIMIT', 'CLIP text exceeds its 77-token limit including special tokens')
        self.context.transforms.append({'type':'tokenization','tokens':len(ids),'maximum':77})
        return np.asarray([ids+[self.pad]*(77-len(ids))],dtype=np.int64)

    def pixels(self,image):
        self.context.transforms.append({'type':'image_processor','resample':'bicubic','shortest_edge':self.edge,'center_crop':self.crop})
        return pixels(image,self.edge,self.crop,Image.Resampling.BICUBIC,self.mean,self.std)

    def encode(self,item,paths):
        part,=item['parts']
        kind=part['type']
        if kind=='text':
            output=self.run('text',{'input_ids':self.tokens(part['text'])})
        elif kind=='image':
            output=self.run('image',{'pixel_values':self.pixels(media.image(paths[part['blob_id']],self.context))})
        else:
            raise Fault('UNSUPPORTED_MODALITY','CLIP accepts text and images')
        vector=output['embedding']
        if vector.shape!=(1,self.settings['dimension']) or not np.isfinite(vector).all():
            raise Fault('PROFILE_MISMATCH','Unexpected CLIP embedding')
        return kind,vector[0],float(output['logit_scale'].item()) if kind=='image' else None

    def process(self,request,paths):
        data=request['input']
        if request['task']=='embedding':
            return {'task':'embedding','vectors':[self.encode(item,paths)[1].tolist() for item in data['items']],
                    'dimension':self.settings['dimension']}
        if request['task']!='scoring':
            raise Fault('UNSUPPORTED_TASK','CLIP supports embedding and scoring')
        kind,query,scale=self.encode(data['query'],paths)
        scores=[]
        for item in data['candidates']:
            other,candidate,other_scale=self.encode(item,paths)
            if other==kind:
                raise Fault('UNSUPPORTED_MODALITY','CLIP scoring requires an image and text')
            scores.append(float(np.dot(query,candidate))*(scale if kind=='image' else other_scale))
        return {'task':'scoring','scores':scores,'meaning':'clip_scaled_cosine','higher_is_better':True}

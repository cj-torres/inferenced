"""ViT class logits and DINOv2 image embeddings from isolated ONNX vision graphs."""
import json
import numpy as np
from PIL import Image

from system_inference.appliance import media
from system_inference.appliance.pipelines import Pipeline
from system_inference.appliance.visual_models import class_index
from system_inference.protocol import Fault
from .image_processing import pixels


class ImageModel(Pipeline):
    def load_processor(self):
        config=json.loads((self.root/'preprocessor_config.json').read_text())
        self.classifier=self.model['recipe']=='vit-imagenet.v1'
        self.mean=np.asarray(config['image_mean'],np.float32)
        self.std=np.asarray(config['image_std'],np.float32)
        if self.classifier:
            self.edge=None
            self.resample=Image.Resampling.BILINEAR
        else:
            self.edge=config['size']['shortest_edge']
            self.resample=Image.Resampling.BICUBIC

    def prepare(self,image):
        self.context.transforms.append({'type':'image_processor','shortest_edge':self.edge,'size':224,
                                       'resample':self.resample.name.lower()})
        return pixels(image,self.edge,224,self.resample,self.mean,self.std)

    def process(self,request,paths):
        data=request['input']
        def infer(item):
            part,=item['parts']
            features=self.prepare(media.image(paths[part['blob_id']],self.context))
            output=self.run('image',{'pixel_values':features})['features']
            dimension=1000 if self.classifier else 768
            if output.shape!=(1,dimension) or not np.isfinite(output).all():
                raise Fault('PROFILE_MISMATCH','Invalid image model output')
            return output[0]
        if self.classifier:
            scores=infer(data['query'])
            labels=self.settings['class_labels']
            return {'task':'scoring','scores':[float(scores[class_index(labels,c['parts'][0]['text'])]) for c in data['candidates']],
                    'higher_is_better':True,'meaning':'imagenet_class_logit'}
        return {'task':'embedding','vectors':[infer(i).tolist() for i in data['items']],'dimension':768}

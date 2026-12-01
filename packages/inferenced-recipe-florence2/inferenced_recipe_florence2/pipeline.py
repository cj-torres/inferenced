"""Caption a single RGB image using a Florence encoder and a greedy BART decoder."""
import numpy as np
from PIL import Image
from tokenizers import Tokenizer
from system_inference.appliance import media
from system_inference.appliance.pipelines import Pipeline
from system_inference.protocol import Fault


def preprocess(image):
    image = image.convert('RGB').resize((768,768), Image.Resampling.BICUBIC)
    pixels = (np.asarray(image,dtype=np.float64)/255).astype(np.float32)
    mean = np.array([.485,.456,.406], dtype=np.float32)
    std = np.array([.229,.224,.225], dtype=np.float32)
    return np.ascontiguousarray(((pixels-mean)/std).transpose(2,0,1)[None])


def select(logits, prefix):
    if len(prefix) == 1:
        return 0  # The pretrained BART generation configuration forces BOS.
    candidates = logits.copy()
    for index in range(len(prefix)-2):
        if prefix[index:index+2] == prefix[-2:]:
            candidates[prefix[index+2]] = -np.inf
    return int(candidates.argmax())


class Florence(Pipeline):
    def load_processor(self):
        self.tokenizer = Tokenizer.from_file(str(self.root/'tokenizer.json'))
        self.prompt_ids = self.tokenizer.encode(self.settings['prompt']).ids

    def caption(self, pixels, limit):
        hidden = self.run('encoder', {'pixel_values':pixels})['encoder_states']
        prefix = [2]
        tokens, selected = [], []
        for _ in range(limit):
            ids = np.ones((1,48),dtype=np.int64)
            ids[0,:len(prefix)] = prefix
            logits = self.run('decoder', {'decoder_ids':ids,'encoder_states':hidden,
                              'position':np.array([len(prefix)-1],dtype=np.int64)})['logits']
            if logits.shape != (51289,) or not np.isfinite(logits).all():
                raise Fault('PROFILE_MISMATCH','Florence returned invalid caption logits')
            token = select(logits,prefix)
            selected.append(float(logits[token]))
            tokens.append(token)
            if token == 2:
                break
            prefix.append(token)
        return tokens, selected, self.tokenizer.decode(tokens,skip_special_tokens=True)

    def process(self, request, paths):
        part = request['input']['messages'][0]['parts'][0]
        image = media.image(paths[part['blob_id']],self.context)
        tokens, _, text = self.caption(preprocess(image), request.get('options',{}).get('max_new_tokens',48))
        self.context.transforms.append({'type':'caption','task_prompt':self.settings['caption_task'],
                                        'visual_tokens':577,'text_prompt_tokens':len(self.prompt_ids)})
        return {'task':'generation','text':text,'finish_reason':'stop' if tokens[-1]==2 else 'length',
                'usage':{'input_tokens':577+len(self.prompt_ids),'output_tokens':len(tokens)}}

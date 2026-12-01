"""SigLIP2 scoring and embedding processors for ONNX inference."""
import json

import numpy as np
from system_inference.protocol import Fault
from system_inference.appliance import media
from system_inference.appliance.pipelines import Pipeline, normalized
from PIL import Image


class SigLIP2(Pipeline):
    def load_processor(self):
        from transformers import AutoTokenizer, AutoImageProcessor
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.root), local_files_only=True, trust_remote_code=False)
        self.image_processor = AutoImageProcessor.from_pretrained(str(self.root), local_files_only=True, trust_remote_code=False)
        self.preprocessor = json.loads((self.root/'preprocessor_config.json').read_text())
        if self.preprocessor.get('image_mean') != [0.5]*3 or self.preprocessor.get('image_std') != [0.5]*3:
            raise Fault('PROFILE_MISMATCH', 'Unrecognized SigLIP image normalization')
        self.size = self.settings['image_size']

    def tokenize(self, text):
        ids = self.tokenizer(text, padding='max_length', max_length=self.settings['max_tokens'],
                             truncation=False, return_tensors='np')['input_ids']
        return ids.astype(np.int64), len(self.tokenizer.encode(text))

    def pixels(self, image):
        return self.image_processor(images=[image], return_tensors='np')['pixel_values'].astype(np.float32)

    image_processor_name = 'transformers.SiglipImageProcessor'

    def prepare(self, item, paths):
        if len(item['parts']) != 1 or item['parts'][0]['type'] not in ('text', 'image'):
            raise Fault('UNSUPPORTED_MODALITY', 'SigLIP accepts an individual text or image item')
        part = item['parts'][0]
        ids, count = self.tokenize(part.get('text', ''))
        if ids.shape[1] > self.settings['max_tokens']:
            raise Fault('TOKEN_LIMIT', 'Text exceeds SigLIP token limit')
        if part['type'] == 'text':
            pixels = np.zeros((1, 3, self.size, self.size), dtype=np.float32)
            self.context.transforms.append({'type': 'tokenization', 'tokens': count,
                                            'padding': 'max_length', 'maximum': self.settings['max_tokens']})
        else:
            pixels = self.pixels(media.image(paths[part['blob_id']], self.context))
            self.context.transforms.append({'type': 'image_processor', 'size': [self.size, self.size],
                                            'implementation': self.image_processor_name,
                                            'backend': self.settings['image_backend'], 'device': 'cpu'})
        return part['type'], {'input_ids': ids, 'pixel_values': pixels}

    def process(self, request, paths):
        if request['task'] == 'embedding':
            vectors = []
            for item in request['input']['items']:
                kind, inputs = self.prepare(item, paths)
                output = self.run('model', inputs)
                vectors.append(normalized(output['text_embeds' if kind == 'text' else 'image_embeds'])[0].tolist())
            return {'task': 'embedding', 'vectors': vectors, 'dimension': len(vectors[0])}
        if request['task'] != 'scoring':
            raise Fault('PROFILE_MISMATCH', 'SigLIP task mismatch')
        query_kind, query = self.prepare(request['input']['query'], paths)
        scores = []
        for candidate in request['input']['candidates']:
            kind, inputs = self.prepare(candidate, paths)
            if kind == query_kind:
                raise Fault('UNSUPPORTED_MODALITY', 'SigLIP scoring compares text with images')
            merged = {'input_ids': query['input_ids'] if query_kind == 'text' else inputs['input_ids'],
                      'pixel_values': inputs['pixel_values'] if kind == 'image' else query['pixel_values']}
            output = self.run('model', merged)
            scores.append(float(output['logits_per_text'].reshape(-1)[0]))
        return {'task': 'scoring', 'scores': scores, 'meaning': 'siglip_pairwise_logit', 'higher_is_better': True}


class SigLIP2Pillow(SigLIP2):
    """Fixed-size SigLIP processor for an exported Gemma tokenizer and RGB image graph."""

    image_processor_name = 'Pillow.bilinear'

    def load_processor(self):
        from tokenizers import Tokenizer

        self.size = self.settings['image_size']
        processor = json.loads((self.root / 'preprocessor_config.json').read_text())
        required = {
            'image_processor_type': 'SiglipImageProcessor',
            'do_resize': True, 'size': {'height': self.size, 'width': self.size},
            'resample': int(Image.Resampling.BILINEAR), 'do_rescale': True,
            'rescale_factor': 1 / 255, 'do_normalize': True,
            'image_mean': [0.5] * 3, 'image_std': [0.5] * 3,
        }
        if any(processor.get(key) != value for key, value in required.items()):
            raise Fault('PROFILE_MISMATCH', 'Unsupported fixed-size SigLIP image processor')
        config = json.loads((self.root / 'tokenizer_config.json').read_text())
        if (config.get('tokenizer_class') != 'GemmaTokenizer' or
                config.get('padding_side') != 'right' or config.get('pad_token') != '<pad>'):
            raise Fault('PROFILE_MISMATCH', 'Unsupported SigLIP text processor')
        self.tokenizer = Tokenizer.from_file(str(self.root / 'tokenizer.json'))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.pad_id = self.tokenizer.token_to_id(config['pad_token'])
        if self.pad_id is None:
            raise Fault('PROFILE_MISMATCH', 'SigLIP padding token is absent')

    def tokenize(self, text):
        ids = self.tokenizer.encode(text).ids
        count = len(ids)
        if count > self.settings['max_tokens']:
            raise Fault('TOKEN_LIMIT', 'Text exceeds SigLIP token limit')
        ids.extend([self.pad_id] * (self.settings['max_tokens'] - count))
        return np.asarray([ids], dtype=np.int64), count

    def pixels(self, image):
        resized = image.resize((self.size, self.size), Image.Resampling.BILINEAR)
        values = np.asarray(resized).astype(np.float32) / np.float32(255)
        normalized_pixels = (values - np.float32(0.5)) / np.float32(0.5)
        return np.ascontiguousarray(normalized_pixels.transpose(2, 0, 1)[None])

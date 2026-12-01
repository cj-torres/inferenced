"""Trusted, offline natural-input procedures over explicit ONNX networks.

These adapters never instantiate a Transformers network. Processor assets are
local-only, and every native session uses the broker's provider boundary.
"""
from __future__ import annotations
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
from ..backends import backend_for
from ..protocol import Fault
from . import media


class Pipeline:
    def __init__(self, model, execution):
        self.model, self.execution = model, execution
        self.root = Path(model['artifact_path'])
        self.settings = model['contract']['settings']
        self.sessions = {}
        self.run_options = None
        self.context = None
        for role, relative in model['networks'].items():
            entry = {'bundle_path': str(self.root), 'bundle_manifest': {'graph': {'path': relative}}, 'execution': execution}
            self.sessions[role] = backend_for(execution)(entry)
        self.load_processor()

    def load_processor(self):
        raise NotImplementedError

    def run(self, role, inputs):
        self.context.check()
        backend = self.sessions[role]
        expected = {v.name for v in backend.session.get_inputs()}
        if set(inputs) != expected:
            raise Fault('PROFILE_MISMATCH', 'Prepared inputs differ from the registered graph signature')
        outputs = backend.run(None, inputs, self.run_options)
        self.context.check()
        return dict(zip((v.name for v in backend.session.get_outputs()), outputs))

    def infer(self, request, paths, context):
        self.context = context
        self.run_options = next(iter(self.sessions.values())).new_run()
        started = time.monotonic()
        value = self.process(request, paths)
        for backend in self.sessions.values():
            if not backend.placement['verified']:
                backend.verify_placement()
        value['receipt'] = {'model_id': self.model['model_id'], 'execution_id': self.execution['execution_id'],
                            'placement': self.execution['device']['type'],
                            'effective_placement': {k: b.placement for k, b in self.sessions.items()},
                            'transformations': context.transforms, 'total_ms': round((time.monotonic()-started)*1000, 3)}
        if self.model.get('vector_space_id'):
            value['receipt']['vector_space_id'] = self.model['vector_space_id']
        return value

    def cancel(self):
        if self.run_options is not None:
            self.run_options.terminate = True


def normalized(values):
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise Fault('WORKER_FAILED', 'Network returned nonfinite features')
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    if np.any(norms < 1e-12):
        raise Fault('WORKER_FAILED', 'Network returned degenerate features')
    return values/norms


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


class Whisper(Pipeline):
    def load_processor(self):
        from transformers import WhisperFeatureExtractor, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.root),local_files_only=True,trust_remote_code=False)
        self.features = WhisperFeatureExtractor.from_pretrained(str(self.root),local_files_only=True)
        self.generation = json.loads((self.root/'generation_config.json').read_text())
        if self.features.sampling_rate != 16000 or self.features.feature_size != 128:
            raise Fault('PROFILE_MISMATCH', 'Whisper processor configuration differs from recipe')

    def decode_window(self, samples, language, timestamps):
        features = self.features(samples,sampling_rate=16000,return_tensors='np')['input_features']
        hidden = self.run('encoder', {'input_features': features.astype(np.float32)})['last_hidden_state']
        start = self.generation['decoder_start_token_id']
        cache_session = self.sessions.get('decoder_cached',self.sessions.get('decoder'))
        cache = {v.name: np.zeros((1,20,0,64), dtype=np.float32) for v in cache_session.session.get_inputs() if v.name.startswith('past_key_values.')}
        def step(ids, use_cache):
            role = ('decoder_cached' if use_cache else 'decoder_prefill') if 'decoder_cached' in self.sessions else 'decoder'
            available = {'input_ids': np.asarray([ids],dtype=np.int64),'encoder_hidden_states': hidden,
                'use_cache_branch': np.asarray([use_cache],dtype=np.bool_), **cache}
            required = {v.name for v in self.sessions[role].session.get_inputs()}
            result = self.run(role, {name:available[name] for name in required})
            for key in cache:
                value = result[key.replace('past_key_values.','present.')]
                # Cached branch emits empty cross attention outputs; retain the
                # first cross-attention projection for subsequent token steps.
                if value.size:cache[key] = value
            return result['logits'][0,-1].astype(np.float64)
        if language:
            language_key = language if language.startswith('<|') else '<|'+language+'|>'
            language_id = self.generation['lang_to_id'].get(language_key)
            if language_id is None:
                raise Fault('UNSUPPORTED_OPTION', 'Language must be a supported Whisper language code')
        else:
            logits = step([start],False)
            allowed = list(self.generation['lang_to_id'].values())
            language_id = allowed[int(np.argmax(logits[allowed]))]
        prefix = [start,language_id,self.generation['task_to_id']['transcribe']]
        if not timestamps:prefix.append(self.generation['no_timestamps_token_id'])
        # Recompute prefix after automatic language detection; the discarded
        # cache cannot be reused with a different prefix length.
        for key in cache:cache[key] = np.zeros((1,20,0,64),dtype=np.float32)
        tokens = []
        logits = step(prefix,False)
        maximum = min(448-len(prefix),self.settings['max_output_tokens'])
        eos = self.generation['eos_token_id']
        for index in range(maximum):
            self.context.check()
            logits[self.generation.get('suppress_tokens',[])] = -np.inf
            if index == 0:logits[self.generation.get('begin_suppress_tokens',[])] = -np.inf
            if timestamps:
                self.timestamp_rules(logits,tokens)
            next_id = int(np.argmax(logits))
            if next_id == eos:break
            tokens.append(next_id)
            logits = step([next_id],True)
        else:
            raise Fault('OUTPUT_LIMIT', 'Speech window exceeded its certified output token limit')
        language_name = next(k[2:-2] for k,v in self.generation['lang_to_id'].items() if v == language_id)
        return tokens,language_name

    def timestamp_rules(self, logits, tokens):
        # Whisper timestamps are 20 ms tokens, paired around text. Enforce
        # monotonic boundaries and the original aggregate timestamp rule.
        begin = self.generation['no_timestamps_token_id']+1
        eos = self.generation['eos_token_id']
        logits[begin-1] = -np.inf
        last_timestamp = bool(tokens) and tokens[-1] >= begin
        previous_timestamp = len(tokens) < 2 or tokens[-2] >= begin
        if last_timestamp:
            if previous_timestamp:logits[begin:] = -np.inf
            else:logits[:eos] = -np.inf
        stamps = [t for t in tokens if t >= begin]
        if stamps:
            minimum = stamps[-1] if last_timestamp and not previous_timestamp else stamps[-1]+1
            logits[begin:minimum] = -np.inf
        if not tokens:
            logits[:begin] = -np.inf
            logits[begin+self.generation.get('max_initial_timestamp_index',50)+1:] = -np.inf
        maximum = np.max(logits)
        probabilities = logits-maximum-np.log(np.exp(logits-maximum).sum())
        temporal = probabilities[begin:]
        if np.log(np.exp(temporal).sum()) > np.max(probabilities[:begin]):logits[:begin] = -np.inf

    def process(self, request, paths):
        if request['task'] != 'transcription':raise Fault('PROFILE_MISMATCH','Whisper accepts transcription requests')
        part = request['input']['items'][0]['parts'][0]
        if part['type'] not in ('audio','video') or part['type']=='video' and part['use']!='audio':
            raise Fault('UNSUPPORTED_MODALITY','Whisper requires audio or explicit video audio extraction')
        samples = media.audio(paths[part['blob_id']],self.context,time_range=part.get('range'),track=part.get('track',part.get('audio_track')))
        opts = request.get('options',{});timestamps = opts.get('timestamps',False)
        texts,segments,languages = [],[],[]
        start_offset = part.get('range',{}).get('start_seconds',0)
        for offset in range(0,len(samples),480000):
            window = samples[offset:offset+480000]
            tokens,language = self.decode_window(window,opts.get('language'),timestamps)
            languages.append(language)
            texts.append(self.tokenizer.decode(tokens,skip_special_tokens=True))
            if timestamps:
                begin = self.generation['no_timestamps_token_id']+1
                anchor = None;words = []
                for token in tokens:
                    if token>=begin:
                        stamp = (token-begin)*.02
                        if anchor is not None and words:
                            segments.append({'start_seconds':start_offset+offset/16000+anchor,'end_seconds':start_offset+offset/16000+min(stamp,len(window)/16000),
                                'text':self.tokenizer.decode(words,skip_special_tokens=True)})
                        anchor=stamp;words=[]
                    else:words.append(token)
                if words:raise Fault('WORKER_FAILED','Timestamp sequence ended without a closing boundary')
        self.context.transforms.append({'type':'speech_windows','seconds':30,'overlap_seconds':0,'count':len(texts),'truncated':False})
        result = {'task':'transcription','text':''.join(texts).strip(),'languages':languages,'truncated':False}
        if timestamps:result['segments']=segments
        return result


PIPELINES = {'siglip2.v1': SigLIP2, 'siglip2-pillow.v1': SigLIP2Pillow, 'whisper.v1': Whisper}

def create(model, execution):
    if model['recipe']=='qwen3vl.v1':
        from .qwen import QwenVL
        return QwenVL(model,execution)
    kind = PIPELINES.get(model['recipe'])
    if kind is None:raise Fault('NEEDS_ADAPTER','Model recipe implementation is unavailable')
    return kind(model, execution)

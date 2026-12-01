"""Whisper speech preprocessing and greedy ONNX decoding."""
import json

import numpy as np
from system_inference.protocol import Fault
from system_inference.appliance import media
from system_inference.appliance.pipelines import Pipeline


class Whisper(Pipeline):
    def load_processor(self):
        from transformers import WhisperFeatureExtractor, AutoTokenizer
        from system_inference.appliance.whisper_models import kind_for
        config = json.loads((self.root/'config.json').read_text())
        from system_inference.appliance.whisper_models import CT2
        if kind_for(config) == CT2:
            from .ct2_processor import load
            self.tokenizer, self.features, self.generation = load(self.root, config)
            self.empty_cache_shape = (1, 12, 0, 64)
            return
        heads = config['decoder_attention_heads']
        self.empty_cache_shape = (1, heads, 0, config['d_model'] // heads)
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.root),local_files_only=True,trust_remote_code=False)
        self.features = WhisperFeatureExtractor.from_pretrained(str(self.root),local_files_only=True)
        self.generation = json.loads((self.root/'generation_config.json').read_text())
        if self.features.sampling_rate != 16000 or self.features.feature_size != config['num_mel_bins']:
            raise Fault('PROFILE_MISMATCH', 'Whisper processor configuration differs from recipe')

    def decode_window(self, samples, language, timestamps):
        features = self.features(samples,sampling_rate=16000,return_tensors='np')['input_features']
        hidden = self.run('encoder', {'input_features': features.astype(np.float32)})['last_hidden_state']
        start = self.generation['decoder_start_token_id']
        cache_session = self.sessions.get('decoder_cached',self.sessions.get('decoder'))
        cache = {v.name: np.zeros(self.empty_cache_shape, dtype=np.float32) for v in cache_session.session.get_inputs() if v.name.startswith('past_key_values.')}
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
        for key in cache:cache[key] = np.zeros(self.empty_cache_shape,dtype=np.float32)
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
            if index + 1 < maximum:
                logits = step([next_id],True)
        else:
            if self.settings.get('on_token_limit') != 'truncate':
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
        # A preceding boundary can mask every timestamp, giving a log mass of -inf.
        if np.logaddexp.reduce(temporal) > np.max(probabilities[:begin]):
            logits[:begin] = -np.inf

    def process(self, request, paths):
        if request['task'] != 'transcription':raise Fault('PROFILE_MISMATCH','Whisper accepts transcription requests')
        part = request['input']['items'][0]['parts'][0]
        if part['type'] not in ('audio','video') or part['type']=='video' and part['use']!='audio':
            raise Fault('UNSUPPORTED_MODALITY','Whisper requires audio or explicit video audio extraction')
        samples = media.audio(paths[part['blob_id']],self.context,time_range=part.get('range'),track=part.get('track',part.get('audio_track')))
        opts = request.get('options',{});timestamps = opts.get('timestamps',False)
        texts,segments,languages = [],[],[]
        truncated = False
        start_offset = part.get('range',{}).get('start_seconds',0)
        for offset in range(0,len(samples),480000):
            window = samples[offset:offset+480000]
            tokens,language = self.decode_window(window,opts.get('language'),timestamps)
            limited = self.settings.get('on_token_limit') == 'truncate' and len(tokens) == self.settings['max_output_tokens']
            truncated = truncated or limited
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
                if words and not limited:raise Fault('WORKER_FAILED','Timestamp sequence ended without a closing boundary')
        self.context.transforms.append({'type':'speech_windows','seconds':30,'overlap_seconds':0,'count':len(texts),'truncated':truncated})
        result = {'task':'transcription','text':''.join(texts).strip(),'languages':languages,'truncated':truncated}
        if timestamps:result['segments']=segments
        return result

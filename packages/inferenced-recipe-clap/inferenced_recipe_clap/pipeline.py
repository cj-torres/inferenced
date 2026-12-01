"""Score text labels against one short audio clip using both CLAP towers."""
import numpy as np
from tokenizers import Tokenizer

from system_inference.appliance import media
from system_inference.appliance.pipelines import Pipeline
from system_inference.protocol import Fault


def short_features(samples, filters):
    if samples.ndim != 1 or not 1 <= samples.size <= 480000:
        raise Fault('INPUT_LIMIT', 'CLAP accepts one nonempty clip of at most ten seconds')
    repeated = np.tile(samples, 480000 // samples.size)
    signal = np.pad(repeated, (0, 480000-repeated.size))
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(signal, 512, mode='reflect'), 1024)[::480]
    spectrum = np.fft.rfft(frames * np.hanning(1025)[:-1], axis=1).astype(np.complex64)
    power = np.abs(spectrum, dtype=np.float64)**2
    mel = (10*np.log10(np.maximum(1e-10, power @ filters))).astype(np.float32)
    return np.tile(mel[None,None], (1,4,1,1))


class Clap(Pipeline):
    def load_processor(self):
        self.filters = np.load(self.root/'onnx/mel.npy', allow_pickle=False)
        if self.filters.shape != (513,64) or not np.isfinite(self.filters).all():
            raise Fault('PROFILE_MISMATCH', 'Invalid CLAP mel filter bank')
        self.tokenizer = Tokenizer.from_file(str(self.root/'tokenizer.json'))
        self.tokenizer.no_truncation()
        self.tokenizer.enable_padding(length=77, pad_id=1, pad_token='<pad>')

    def encode(self, captions):
        encoded = self.tokenizer.encode_batch(list(captions))
        if any(len(item.ids) > 77 for item in encoded):
            raise Fault('TOKEN_LIMIT', 'CLAP labels accept at most 77 tokens including special tokens')
        return encoded

    def score(self, features, encoded):
        audio = self.run('audio', {'input_features': features})['scaled_audio']
        labels = []
        for item in encoded:
            feeds = {'input_ids': np.array([item.ids], dtype=np.int64),
                     'attention_mask': np.array([item.attention_mask], dtype=np.int64)}
            labels.append(self.run('text', feeds)['text_embedding'][0])
        scores = np.stack(labels) @ audio[0]
        if not np.isfinite(scores).all():
            raise Fault('PROFILE_MISMATCH', 'CLAP returned invalid similarity scores')
        return scores.tolist()

    def process(self, request, paths):
        value = request['input']
        query = value['query']['parts'][0]
        captions = [item['parts'][0]['text'] for item in value['candidates']]
        encoded = self.encode(captions)
        path = paths[query['blob_id']]
        samples = media.audio(path, self.context, sample_rate=48000, time_range=query.get('range'),
                              track=query.get('track'), max_seconds=10)
        scores = self.score(short_features(samples, self.filters), encoded)
        return {'task':'scoring', 'scores': scores, 'higher_is_better': True,
                'meaning':'CLAP audio-to-text similarity logits in candidate order.'}

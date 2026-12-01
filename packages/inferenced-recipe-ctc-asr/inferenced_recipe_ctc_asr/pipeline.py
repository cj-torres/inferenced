"""Single-clip CPU wav2vec2 normalization and greedy CTC decoding."""
from itertools import groupby
import json

import numpy as np
from system_inference.appliance import media
from system_inference.appliance.pipelines import Pipeline
from system_inference.protocol import Fault


def normalize(samples):
    return ((samples - samples.mean()) / np.sqrt(samples.var() + 1e-7)).astype(np.float32)[None, :]


def decode(ids, vocabulary, blank):
    # A repeated token separated by a blank represents two output characters.
    parts = (vocabulary[index] for index, _ in groupby(ids) if index != blank)
    return ''.join(' ' if token == '|' else token for token in parts).strip()


class Wav2Vec2CTC(Pipeline):
    def load_processor(self):
        vocabulary = json.loads((self.root/'vocab.json').read_text())
        self.vocabulary = {index: token for token, index in vocabulary.items()}
        self.blank = vocabulary['<pad>']

    def logits(self, samples):
        if not self.settings['minimum_samples'] <= len(samples) <= self.settings['max_clip_seconds'] * self.settings['sample_rate']:
            raise Fault('INPUT_LIMIT', 'CTC speech selection must be between 25 milliseconds and ten seconds')
        return self.run('model', {'input_values': normalize(samples)})['logits'][0]

    def process(self, request, paths):
        part = request['input']['items'][0]['parts'][0]
        samples = media.audio(paths[part['blob_id']], self.context, sample_rate=self.settings['sample_rate'],
                              time_range=part.get('range'), track=part.get('track'), max_seconds=self.settings['max_clip_seconds'])
        logits = self.logits(samples)
        text = decode(logits.argmax(axis=-1), self.vocabulary, self.blank)
        self.context.transforms.append({'type':'ctc_decode','method':'greedy','frames':len(logits)})
        return {'task':'transcription','text':text,'languages':[self.settings['language']],'truncated':False}

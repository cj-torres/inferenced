"""Whisper's 80-band mel input and the tokenizer shipped in the CTranslate2 checkpoint."""
import numpy as np
from tokenizers import Tokenizer
from transformers import WhisperFeatureExtractor


class WindowFeatures:
    """Pad after log-mel normalization, as in Faster Whisper's segmented decoder."""
    def __init__(self):
        self.extractor = WhisperFeatureExtractor(feature_size=80)

    def __call__(self, samples, *, sampling_rate, return_tensors):
        if sampling_rate != 16000 or return_tensors != 'np':
            raise ValueError('The CTranslate2 window requires 16 kHz samples and NumPy output')
        waveform = np.pad(np.asarray(samples, dtype=np.float32), (0, 160))[None]
        mel = self.extractor._np_extract_fbank_features(waveform, 'cpu')[0, :, :-1]
        output = np.zeros((1, 80, 3000), dtype=np.float32)
        frames = min(mel.shape[1], 3000)
        output[0, :, :frames] = mel[:, :frames]
        return {'input_features':output}


class TextDecoder:
    def __init__(self, tokenizer, timestamp_begin):
        self.tokenizer = tokenizer
        self.timestamp_begin = timestamp_begin

    def decode(self, ids, *, skip_special_tokens=True):
        if skip_special_tokens:
            ids = [i for i in ids if i < self.timestamp_begin]
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)


def load(source, config):
    tokenizer = Tokenizer.from_file(str(source/'tokenizer.json'))
    no_timestamps = tokenizer.token_to_id('<|notimestamps|>')
    generation = {
        'lang_to_id': {tokenizer.id_to_token(i):i for i in config['lang_ids']},
        'task_to_id': {'transcribe':tokenizer.token_to_id('<|transcribe|>')},
        'decoder_start_token_id':tokenizer.token_to_id('<|startoftranscript|>'),
        'eos_token_id':tokenizer.token_to_id('<|endoftext|>'),
        'no_timestamps_token_id':no_timestamps,
        'begin_suppress_tokens':config['suppress_ids_begin'],
        'suppress_tokens':config['suppress_ids'],
        'max_initial_timestamp_index':50,
    }
    return TextDecoder(tokenizer, no_timestamps+1), WindowFeatures(), generation

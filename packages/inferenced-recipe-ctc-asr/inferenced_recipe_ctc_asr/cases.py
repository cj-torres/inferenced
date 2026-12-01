"""Licensed human speech, range, silence and duration-boundary qualification inputs."""
from pathlib import Path
import wave
import numpy as np


def cases(language, fixtures=None):
    directory = Path(fixtures) if fixtures else Path(__file__).with_name('fixtures')
    with wave.open(str(directory/(language+'.wav')), 'rb') as stream:
        if (stream.getframerate(), stream.getsampwidth(), stream.getnchannels()) != (16000, 2, 1):
            raise ValueError('Expected 16 kHz mono PCM16 speech fixture')
        speech = np.frombuffer(stream.readframes(stream.getnframes()), dtype='<i2').astype(np.float32) / 32768
    return {'speech': speech, 'range': speech[16000:48000], 'silence': np.zeros(8000, np.float32),
            'ten_seconds': np.pad(speech * np.float32(0.25), (0, 160000 - len(speech)))}


def sample_logits(logits):
    # Distributed time and vocabulary coordinates keep the native certificate compact.
    times = np.linspace(0, len(logits)-1, min(32, len(logits)), dtype=np.int64)
    labels = np.linspace(0, logits.shape[1]-1, min(32, logits.shape[1]), dtype=np.int64)
    return logits[np.ix_(times, labels)]

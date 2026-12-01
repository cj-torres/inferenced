"""Analytic PCM cases for the short-clip audio/text qualification."""
import numpy as np


def cases():
    labels = ('a steady electronic tone', 'human speech', 'the sound of rainfall')
    tone = np.sin(np.arange(48000) * (2*np.pi*440/48000))
    chirp = np.sin(np.arange(36001)**2 * (2*np.pi*1100/(48000*36001)))
    for signal, captions in ((tone, labels), (chirp, labels[::-1]), (np.zeros(480000), labels[1:])):
        # The same PCM quantization as the public WAV input.
        yield (signal*8192).astype('<i2').astype(np.float32)/32768, captions


def samples_for_comparison(features):
    return features[0, 0, ::43, ::5].tolist()

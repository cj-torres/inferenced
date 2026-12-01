# Transcribe English audio with WhisperKit Tiny on CPU

The standalone builder converts the `openai_whisper-tiny.en` variant into three ONNX graphs. It reads the mel spectrogram, audio encoder and cached text decoder programs directly from WhisperKit’s pinned Core ML distribution. It preserves the FP16 parameter values and performs CPU arithmetic in FP32. The runner accepts one mono, 16 kHz, 16-bit PCM WAV of up to 30 seconds. [WhisperKit source](https://huggingface.co/argmaxinc/whisperkit-coreml/tree/0f63a7800b00dd0226abd051b906c246e1907482/openai_whisper-tiny.en)

From an inferenced source checkout with `hf-infget` installed, prepare a Linux Python 3.12 build environment. The optional Whisper wheel supplies the fixed qualification audio.

```sh
/usr/bin/python3 -m venv whisperkit-build
whisperkit-build/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
whisperkit-build/bin/python -m pip install ./packages/inferenced-recipe-whisper \
  transformers==5.5.0 tokenizers==0.22.2 onnx==1.19.0 onnxruntime==1.29.0 numpy
hf-infget build-onnx argmaxinc/whisperkit-coreml --output whisperkit-tiny-en --python "$PWD/whisperkit-build/bin/python"
```

For transcription, the output directory can be moved to another machine with CPU ONNX Runtime, NumPy and tokenizers.

```sh
python3 -m venv whisperkit-run
whisperkit-run/bin/python -m pip install onnxruntime==1.29.0 numpy tokenizers==0.22.2
whisperkit-run/bin/python whisperkit-tiny-en/transcribe.py speech.wav --timestamps
```

The JSON result includes the decoded text, token IDs, and how generation ended. `--timestamps` includes segment timestamp tokens and their positions in seconds. The default token budget is 64. A lower `--max-tokens` value produces a bounded prefix. With `finish` set to `length`, there may be more text beyond the returned prefix.

The build compared every unique learned weight in the original checkpoint, covering 167 tensors and 37,760,256 parameters. All matched the WhisperKit FP16 bytes after accounting for tensor layout. Five CPU reference cases matched every emitted token, including the 0.0 s and 5.0 s boundary tokens on a synthetic English speech clip. The silence fixture reproduced the checkpoint’s “you” hallucination. The receipt records differences between intermediate audio features even where decoded tokens agreed. [Original English-tiny checkpoint](https://huggingface.co/openai/whisper-tiny.en/tree/87c7102498dcde7456f24cfd30239ca606ed9063)

These checks use the original Transformers implementation as their independent reference. Prediction through Apple’s Core ML framework requires macOS and was untested in this Linux qualification. [Apple’s Core ML prediction guide](https://apple.github.io/coremltools/docs-guides/source/model-prediction.html)

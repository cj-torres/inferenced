# Build and run XTTS-v2 speech synthesis

The XTTS-v2 builder produces two CPU ONNX graphs and a WAV writer. The decoder generates acoustic codes and speech latents. The vocoder turns those latents into mono 24 kHz audio. This build uses English and the checkpoint’s shipped “Claribel Dervla” voice. Both graphs run outside the daemon.

The builder downloads the pinned 1.87 GB native checkpoint and the speaker and tokenizer files. The source uses the Coqui Public Model License, which limits use of the model and its outputs to non-commercial purposes. A copy accompanies the graphs. [Pinned upstream license](https://huggingface.co/coqui/XTTS-v2/blob/6c2b0d75eae4b7047358e3b6bd9325f857d43f77/LICENSE.txt)

Use a dedicated Linux Python 3.12 environment for the native reference and exporter. The serving daemon and its recipe environments can stay as installed.

```bash
/usr/bin/python3 -m venv xtts-build
xtts-build/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu \
  torch==2.11.0 torchaudio==2.11.0 torchvision==0.26.0
xtts-build/bin/python -m pip install coqui-tts==0.28.0 transformers==4.57.6 \
  torchcodec==0.11.1 six==1.17.0 onnx==1.19.0 onnxruntime==1.29.0
hf-infget build-onnx coqui/XTTS-v2 --output xtts-en --python "$PWD/xtts-build/bin/python"
xtts-build/bin/python xtts-en/synthesize.py --text 'Hello.' --output hello.wav
```

For an application that already has XTTS English token IDs, the WAV writer needs only NumPy and CPU ONNX Runtime. The following IDs encode “Hello.” and include its English language token.

```bash
python -m venv xtts-run
xtts-run/bin/python -m pip install numpy onnxruntime==1.29.0
xtts-run/bin/python xtts-en/synthesize.py --text-ids '[259,62,84,28,9]' --output hello-tokens.wav
```

The runner accepts up to 399 source tokens and greedily generates at most 64 acoustic codes. Its JSON output reports the sample count and whether generation reached EOS or the selected code budget. A result with `"finish": "length"` can end partway through an utterance. `--max-codes` can lower the budget. Each run writes a new output file.

The build checks “Hello.”, “Good morning.” and an eight-code capped “Yes.” against the original Coqui implementation. It compares all generated acoustic code IDs, speech latents, sample counts and waveform values. The build receipt records each fixture’s token IDs, waveform cosine similarity and maximum sample error.

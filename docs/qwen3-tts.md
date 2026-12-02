# Short English speech with Qwen3-TTS Base

`hf-infget build-onnx Qwen/Qwen3-TTS-12Hz-1.7B-Base` prepares a standalone CPU bundle for short English phrases. Speech synthesis takes English text and a reference voice WAV, then writes a mono WAV at 24 kHz. The bundle runs eight ONNX components for text and acoustic embeddings, generation, speaker encoding and waveform processing.

Install the release's `hf-infget[qwen-tts]` extra in a dedicated Python 3.12+ environment. From a checkout with its matching client SDK, the following commands build the bundle and speak a greeting.

```bash
/usr/bin/python3 -m venv "$PWD/tts-env"
"$PWD/tts-env/bin/python" -m pip install ./packages/inference-client './packages/hf-infget[qwen-tts]'
"$PWD/tts-env/bin/hf-infget" build-onnx Qwen/Qwen3-TTS-12Hz-1.7B-Base \
  --python "$PWD/tts-env/bin/python" --output "$PWD/qwen3-tts-base"
"$PWD/tts-env/bin/python" -m hf_infget.qwen_tts_worker "$PWD/qwen3-tts-base" \
  --text 'Hello.' --reference speaker.wav --output hello.wav
```

Supply a **mono, 24 kHz, 16-bit signed PCM WAV lasting one to ten seconds** for `--reference`. Pick a new filename for the output. The worker uses the reference clip's speaker embedding. It accepts up to 96 text tokens and produces up to 25 acoustic frames, or two seconds. Set `--max-frames` to a smaller number to shorten the limit. The JSON result reports the sample rate, duration, checksum and whether the phrase reached the frame limit.

The build downloads about 8.1 GiB of pinned files. It verifies data from the pinned Qwen repository and the ONNX conversion, then compares the graphs with outputs collected from the original model. A tested Flite reference voice produced a 1.12-second “Hello.” whose 224 acoustic IDs matched native inference. An independent Whisper model transcribed that WAV as “Hello.” A second phrase, “Good morning.”, reached the two-second limit and was too quiet for an accurate transcription. The tests cover greedy English short-phrase generation with this original Base checkpoint. [Original Qwen checkpoint](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base/tree/fd4b254389122332181a7c3db7f27e918eec64e3) · [Pinned CPU FP32 graphs](https://huggingface.co/onnx-community/Qwen3-TTS-12Hz-1.7B-Base/tree/16ec6f3335d919e0e007d825a6f47fdd2cd77594/cpu_fp32)

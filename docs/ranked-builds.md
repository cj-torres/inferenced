# Build and qualify a ranked ONNX model

A catalog shortcut downloads a pinned checkpoint, installs its optional worker, qualifies it and registers a natural-input task. Use the registered name printed by the installer for subsequent requests. These commands use the release wheels built from the checkout.

```sh
hf-infget builds 22
hf-infget install qwen3-0.6b --wheelhouse "$PWD/wheelhouse"
inference generate qwen3-0.6b-greedy --text 'What is the capital of France?' --max-new-tokens 8 --device cpu
```

The release includes a frozen ranking and artifact manifests for a second operation, `build-onnx`. This command creates a checked local artifact in a new directory. It can be used without a running daemon. Select a December 2026 snapshot rank or a full repository ID. `hf-infget builds` lists the method, expected source-download bytes, available daemon shortcuts and any missing standalone build path. The `coverage_counts` field counts each selected repository once by its highest verified level. The live ranking from `hf-infget top` can change. [Coverage and checkpoint revisions](hub-top-100.md)

## Choose the build environment

Create a dedicated virtual environment using the Linux system Python. This keeps converter dependencies out of the service and client. For a published ONNX graph such as T5-small at rank 14, the checker needs only ONNX and ONNX Runtime and their dependencies.

```sh
/usr/bin/python3 -m venv "$PWD/onnx-builder"
builder="$PWD/onnx-builder/bin/python"
"$builder" -m pip install onnx==1.19.0 onnxruntime==1.29.0
hf-infget build-onnx 14 --python "$builder" --output "$PWD/t5-small-onnx"
```

For an Optimum export, install the CPU reference stack into the builder. The exporter uses FP32. Parameter storage is a lower bound on working memory. A large export can require several times that amount. The command checks the physical and visible cgroup limits before downloading when an FP32 parameter count is available.

```sh
"$builder" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
"$builder" -m pip install 'optimum-onnx==0.1.0' 'optimum==2.1.0' 'transformers==4.57.6' 'onnx==1.19.0' 'onnxruntime==1.29.0'
```

GPT-OSS-20B uses a CPU INT4 GenAI decoder and the original Harmony message format. [Build and run GPT-OSS-20B](gptoss-int4.md)

For Qwen3‑4B and other listed INT4 decoders, use the optional GenAI exporter and runner. [Build and run Qwen INT4](qwen-int4.md)

Qwen3.5-9B uses a separate text-only conversion and the original embedding table. [Build and run Qwen3.5-9B](qwen35-9b-text.md)

Qwen3.5-2B uses two INT4 graphs for single-turn text generation. The generated directory includes a CPU runner. [Build and run Qwen3.5-2B](qwen35-text-onnx.md)

Use a separate builder for each specialized export. Start with the checker and CPU PyTorch above. Add the dependencies for the selected method.

| Method | Additional build dependencies | Output and qualification |
| --- | --- | --- |
| `whisperkit-tiny-en` | CPU PyTorch, Transformers and release Whisper fixtures. [Build and transcribe](whisperkit-onnx.md) | Translates the English Tiny mel, encoder and cached decoder programs from the ranked WhisperKit repository. |
| `chronos-forecast` | `chronos-forecasting==2.3.2` | A univariate forecast graph takes 64 observations and returns the 0.1, 0.5 and 0.9 quantiles for each of 16 future steps. Every build compares against the pinned native checkpoint. |
| `kronos-tokenizer` | `transformers==4.57.6`, `huggingface-hub`, `safetensors`, `pandas` and `einops` | Encodes 32 normalized rows of six market features into codebook IDs and reconstructs the input coordinates. The build checks all integer IDs and floating-point reconstruction. |
| `wespeaker` | Matching CPU `torchaudio==2.11.0` from the PyTorch CPU index, and `einops` | Accepts one second of 16 kHz mono, signed 16-bit PCM carried in int64. It compares the 256 output coordinates against Kaldi feature extraction and the native WeSpeaker ResNet34. |
| `adetailer-yolo` | Matching CPU `torchvision==0.26.0` and `ultralytics==8.4.224` | Exports 12 detector and segmentation heads. Inputs are 640×640 RGB tensors. Outputs include decoded boxes and class scores before NMS and, where present, mask coefficients and prototypes. |
| `xtts-synthesis` | See the dedicated build environment and native license. [XTTS guide](xtts-onnx.md) | Exports the acoustic decoder and vocoder for fixed-voice English speech at 24 kHz. |
| `omnivoice` | `omnivoice==0.2.1`, `transformers==5.5.0`, CPU Torch and matching Torchaudio 2.11.0 | Exports the acoustic LM and codec decoder. The short-phrase sampler checks all 200 generated code IDs against native inference for each of two phrases. |
| `pulsevad` | `gguf==0.19.0` | Reads the actual FP32 weights of the 2.1k and 81k PulseVAD networks in audio.cpp. One 200 ms window at 16 kHz produces two speech probabilities. The native checkpoints and NumPy frontend supply the reference. |
| `kokoro-tts` | `transformers==4.57.6`, `loguru==0.7.3` and `attrs==25.4.0` | Produces a phoneme-to-waveform graph, ID vocabulary and the af_heart voice table. Checks exact token durations, waveform length, loudness and speech-band energy against the native stochastic vocoder. Output samples run at 24 kHz. |

A recipe may use a second pinned repository for an existing conversion. Its source identity, independently checked output comparisons and companion artifact hashes are recorded separately. Qwen3-TTS uses this route for speaker-conditioned short English speech. [Qwen3-TTS setup and verification](qwen3-tts.md)

The downloader verifies the size and byte identity of each staged asset. For Kronos, WeSpeaker, PulseVAD and Kokoro, it also fetches a small, explicitly pinned set of reference files. Their content hashes are cached alongside the Hub cache and rechecked on reuse. With both sets of assets cached, `HF_HUB_OFFLINE=1` reuses them without contacting either host. The worker runs in Bubblewrap without network access and verifies each ONNX graph by loading it in the CPU execution provider. The output includes `build-receipt.json` with the source revision, file hashes, graph input/output descriptions, software versions and any additional native comparisons. A failed build leaves the destination available for a retry. Graph loading alone establishes the ability to open the artifact. Task-level evidence appears separately in the coverage table.

## Register a raw tensor profile

Chronos, Kronos, WeSpeaker and PulseVAD builds also write a broker bundle, a tensor contract and independent native fixtures. Keep the build directory at its final location. The following example prepares a CPU proposal for Chronos Bolt. Use the daemon's CPU runtime with `inferenced[cpu]` installed and a delegated systemd user scope, as described in the installation guide.

```sh
hf-infget build-onnx 77 --python "$builder" --output "$PWD/chronos-bolt"
systemd-run --user --pipe --wait --collect -p Delegate=yes -p MemoryMax=9G \
  "$venv/bin/python" -m system_inference.certification "$PWD/chronos-bolt" chronos-bolt "$PWD/chronos-proposal.json" --load-memory-mib 3072
```

Review the proposal, its measured evidence, the registry's current revision and the path to the model. Publish the reviewed proposal to your registry. Grant the relevant caller and purpose access to the returned profile ID in the service configuration.

```sh
"$venv/bin/python" -m system_inference.bundle publish --proposal "$PWD/chronos-proposal.json" \
  --registry "$registry" --approve-digest "$approval_digest" --expected-revision "$revision"
```

A raw client supplies tensors using the pinned names, shapes and dtypes. The examples above expose `history` → `forecast_quantiles`, `waveform` → `embedding`, and the Kronos feature-to-codebook contract in its generated `contract.json`. [Per-user service and raw client](inferenced-0.4.md)


## Encode and decode a short video with the MiniMax-H3 VAE

Rank 7 covers the ranked collection’s video codec. The low-memory CPU path splits its decoder into sequential stages that share one weight file. The supported frame geometry, encoding and reconstruction commands are in the component guide. [MiniMax-H3 video codec](minimax-video-vae.md)

## Build Z-Image-Turbo or read a page with Unlimited-OCR

Rank 24 runs nine-step text-to-image generation on the RTX 3090. Its CPU build and CUDA sampler use separate optional environments. Rank 64 performs single-page OCR on CPU and returns text, boxes and generated token IDs. [Z-Image-Turbo build and sampling](z-image.md) · [Unlimited-OCR build and reading](unlimited-ocr-onnx.md)

## Run Qwen3.8-27B on CPU

Rank 67 includes AMD’s INT4 language decoder and FP32 embedding and vision graphs. The release guide covers ordinary text and image generation, a sandboxed tool-selection example, startup time and memory requirements. [Qwen3.8-27B instructions and evidence](qwen38-onnx.md)

## Ask Qwen3-VL-8B about an image

The rank 96 standalone recipe uses the CPU INT4 vision, embedding and text graphs. Install `hf-infget[genai]`, `onnx==1.19.0` and `tokenizers==0.22.2` in a separate builder environment. For serving, the `genai` extra supplies the numeric runtime. Use a PNG 32–512 pixels on each side and a single text question. The runner accepts up to 64 new tokens.

```sh
hf-infget build-onnx 96 --python "$builder" --output "$PWD/qwen3-vl-8b"
python -m hf_infget.qwen_vl_int4 "$PWD/qwen3-vl-8b" --image square.png \
  --prompt 'What color fills the image? Answer with one word.' --max-new-tokens 6
```

The same question returned `Red` and `blue` for the corresponding solid 256×256 squares. The 151,669 vocabulary entries and six normalization tensors from layers 0, 17 and 35 matched the ranked checkpoint. The tests cover greedy single-image inference on CPU. Native logit parity, video and tool calling remain unqualified. [Original checkpoint](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b) · [Published ONNX conversion](https://huggingface.co/onnx-community/Qwen3-VL-8B-Instruct-ONNX/tree/b6d9e18f7dc983ab9b443d73e43e3f0021e34ee7)

## Generate an image with SDXL

Rank 79 supplies the two text encoders, UNet, VAE encoder and VAE decoder from the same immutable SDXL base 1.0 revision. Build the pinned directory using the published-graph environment above. Installing `hf-infget[sdxl]` in a separate sampler environment adds CPU ONNX Runtime, NumPy, Tokenizers and Pillow. Point the sampler at the built directory.

```sh
hf-infget build-onnx 79 --python "$builder" --output "$PWD/sdxl-base"
python -m hf_infget.sdxl_worker "$PWD/sdxl-base" --prompt 'a photograph of a red lighthouse on a rocky island under a blue summer sky' \
  --seed 947 --steps 12 --width 512 --height 512 --output lighthouse.png
```

The 12-step CPU qualification took 351 seconds including validation on the test host. Repeating the sampler with the same configuration produced the same image bytes. The five component sessions, two text tokenizers, Euler schedule and decoded image were exercised outside the broker.


## Synthesize a short phrase with OmniVoice

Build rank 84 in its dedicated reference environment. The waveform runner needs NumPy, Tokenizers and ONNX Runtime alongside the downloader. It accepts a short plain-English phrase and writes one second of mono 24 kHz audio. Its eight greedy refinement steps use a fixed voice-generation configuration. The separately tested reference-audio encoder differed on residual code IDs and is excluded from this artifact.

```sh
hf-infget build-onnx 84 --python "$builder" --output "$PWD/omnivoice"
python -m hf_infget.omnivoice_sample "$PWD/omnivoice" --text 'Thank you.' --output thanks.wav
```

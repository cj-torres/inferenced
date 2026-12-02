# Model coverage

The examples below use pinned model checkpoints. Use `hf-infget catalog` for available shortcuts and their exact source revisions.

## Install a model for the daemon

Run `hf-infget install SHORTCUT` to install its recipe worker, qualify the checkpoint locally, and register its name. Use that name with `inference`. [Installation and worker dependencies](catalog.md)

| Task | Checkpoint | Install shortcut | Registered name |
| --- | --- | --- | --- |
| Sentence embeddings | all-MiniLM-L6-v2 | `minilm` | `all-minilm-l6-v2` |
| Passage reranking | MS MARCO MiniLM-L6-v2 | `ms-marco-reranker` | `ms-marco-minilm-l6` |
| Text generation | Qwen3-0.6B | `qwen3-0.6b` | `qwen3-0.6b-greedy` |
| Image–text scoring | SigLIP2 base | `siglip2` | `siglip2-score` |
| Image captioning | Florence-2 base | `florence2` | `florence2-base-caption` |
| Audio–text scoring | CLAP HTSAT fused | `clap` | `clap-htsat-fused` |
| Speech transcription | Whisper large-v3-turbo | `whisper` | `whisper-large-v3-turbo` |

## Register a raw tensor profile

These builds include named tensor contracts and comparison fixtures. Certify and register a profile with the broker before sending its named arrays. [Build and publish a tensor profile](onnx-builds.md#register-a-raw-tensor-profile)

| Repository | Task | Qualified result |
| --- | --- | --- |
| `autogluon/chronos-bolt-small` | Univariate time-series forecasting | Three forecast quantiles at each of 16 future steps |
| `NeoQuasar/Kronos-Tokenizer-base` | Encode and reconstruct market features | Codebook IDs and reconstructed features |
| `pyannote/wespeaker-voxceleb-resnet34-LM` | Speaker representation | A 256-coordinate embedding from one second of 16 kHz mono audio |

## Run a standalone ONNX build

These builds run in their own environments. Use the linked guide for dependencies, sample commands, and the tested input and output limits.

| Checkpoint | Tested use | Guide |
| --- | --- | --- |
| Qwen3.8-27B | CPU text and single-image prompts | [Qwen3.8](qwen38-onnx.md) |
| SDXL base 1.0 | CPU text-to-image sampling at 512 × 512 | [SDXL](onnx-builds.md#generate-an-image-with-sdxl) |
| Z-Image-Turbo | CUDA text-to-image sampling | [Z-Image](z-image.md) |
| Unlimited-OCR | Single-page OCR with text and boxes on CPU | [Unlimited-OCR](unlimited-ocr-onnx.md) |
| Qwen3-TTS-12Hz-1.7B-Base | Short English speech synthesis using a reference voice | [Qwen3-TTS](qwen3-tts.md) |
| MiniMax-H3 video VAE | Encode and reconstruct a small RGB clip | [MiniMax-H3 codec](minimax-video-vae.md) |

To check a different pinned checkpoint against one of the shared forward recipes, use `hf-infget qualify-onnx`. [ONNX qualification](onnx-coverage.md)

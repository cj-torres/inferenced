# Build and run a Qwen INT4 ONNX model

`hf-infget build-onnx` exports the ranked, pinned Qwen checkpoint in an offline worker. The artifact contains a decoder graph, external weights, tokenizer, chat template and ONNX Runtime GenAI configuration. `hf-infget-genai` runs this directory directly. The installer needs Linux, Python 3.12 and bubblewrap.

Create a dedicated build environment and install the CPU version of PyTorch followed by this release’s downloader wheel and matching client wheel. Run these commands in the directory containing the release wheels.

```sh
/usr/bin/python3 -m venv .venv-qwen-build
.venv-qwen-build/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.11.0+cpu'
.venv-qwen-build/bin/python -m pip install ./inference_client-0.4.2rc6-py3-none-any.whl './hf_infget-0.4.2rc6-py3-none-any.whl[genai-export]'
.venv-qwen-build/bin/hf-infget build-onnx Qwen/Qwen3-4B-Instruct-2507 \
  --python "$PWD/.venv-qwen-build/bin/python" --output "$PWD/qwen-4b-int4"
.venv-qwen-build/bin/hf-infget-genai "$PWD/qwen-4b-int4" \
  --prompt 'Answer with only the integer. What is 7 times 8?' --max-new-tokens 8
```

Each row accepts the same build command with the repository ID shown. The source column is the size of the pinned download. The artifact column counts the ONNX graph and external weights, in decimal GB. Qualification compares four greedy completions of up to six tokens each against the original BF16 checkpoint, counting the end-of-sequence token when produced.

| Rank | Repository | Source | ONNX artifact | First tokens matching native | Complete continuations matching native |
| ---: | --- | ---: | ---: | ---: | ---: |
| 17 | `Qwen/Qwen3-4B-Instruct-2507` | 8.06 GB | 2.65 GB | 4/4 | 2/4 |
| 20 | `Qwen/Qwen3-14B` | 29.55 GB | 11.88 GB | 3/4 | 1/4 |
| 48 | `Qwen/Qwen2.5-7B-Instruct` | 15.24 GB | 6.62 GB | 4/4 | 4/4 |
| 57 | `Qwen/Qwen3-8B` | 16.39 GB | 7.24 GB | 3/4 | 3/4 |

Every generated first token was in the native model’s top five. Rank 20 produced `56` and matched the native arithmetic response through the end-of-sequence token. Its Paris response omitted the native final period, and its two open-ended completions used different wording. The build receipt records native and quantized token IDs, shared prefixes and the hashes of the graph and external weights.

The worker quantizes decoder matrix projections in small blocks with the ONNX Runtime INT4 kernel. The 7B, 8B and 14B checkpoints use separate input and output embeddings, so their input embedding tables stay in FP32. The rank 17 conversion peaked at 10.61 GiB RSS, and CPU generation peaked at 3.80 GiB RSS. The 14B build, including its BF16 reference check, completed in 9 minutes 5 seconds on a 46 GiB Linux host. Its cgroup had a 24 GiB memory cap and zero swap. The shared cache and temporary workspace also require disk space.

To run an existing artifact in another environment, install the client wheel and downloader wheel with the `[genai]` extra. This inference environment requires CPU ONNX Runtime and GenAI. The `--no-thinking` option selects the checkpoint’s non-thinking chat template when it supports one.

# GPT-OSS-20B on CPU

The `openai/gpt-oss-20b` recipe builds a standalone ONNX Runtime GenAI directory for single-turn Harmony text generation. The builder pins the original OpenAI checkpoint and a public CPU INT4 conversion. It replaces one legacy RMS normalization node with the standard opset 23 operation and preserves the external INT4 weights.

## Build

Install the release’s `hf-infget` wheel in your command environment. The worker uses a separate environment for the original model and ONNX Runtime.

```sh
/usr/bin/python3 -m venv .gptoss-build
.gptoss-build/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
.gptoss-build/bin/pip install transformers==5.5.0 tokenizers==0.22.2 \
  onnx==1.19.0 onnxruntime==1.32.0 onnxruntime-genai==0.20.0
hf-infget build-onnx openai/gpt-oss-20b \
  --python "$PWD/.gptoss-build/bin/python" --output "$PWD/gptoss-20b"
```

The download is about 26.92 GB and the output occupies 13.16 GB. The Hub cache, the temporary source copy and the finished graph can coexist during the build. Budget roughly 68 GB of free disk space for a first build. The native reference accounts for all 459 checkpoint tensors. It maps the original MXFP4 weights from disk, expands one expert projection at a time and runs the original Transformers forward in FP32. The receipt lists the pinned files and records each comparison.

## Generate

Install the release’s `hf-infget[genai]` in the serving environment and run a prompt.

```sh
hf-infget-genai ./gptoss-20b \
  --prompt 'What is 9 times 9? Give just the integer.' --max-new-tokens 128
```

With greedy decoding, the model reached the Harmony final channel after 34 generated tokens and answered `81`. The two additional closed-answer checks use a Harmony final-channel prefix. The original and ONNX models both produced `Paris` and `56` as single tokens, then stopped. The original model predicted token 200002 after each answer. The CPU test peaked at approximately 12.4 GiB resident memory. The same tokenizer and chat-template files appear in both pinned repositories. An independent check found exact equality for six normalization tensors spanning the first, middle and final layers.

The original checkpoint and the CPU conversion are available from the Hub. [GPT-OSS-20B](https://huggingface.co/openai/gpt-oss-20b/tree/6cee5e81ee83917806bbde320786a8fb61efebee) · [CPU INT4 ONNX conversion](https://huggingface.co/tonimartir/gpt-oss-20b-onnx-generic-rtn-cpu/tree/736371cc885e0bc058838958b3ab8849ad4abd53)

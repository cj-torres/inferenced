# Qwen3.5-2B text generation

The Qwen3.5-2B build supports single-turn, plain-text prompts with thinking disabled. The CPU runner uses two INT4 ONNX graphs and the source checkpoint’s tokenizer. It carries the convolution, recurrent attention and key/value state across generated tokens. Vision inputs, tool calls, multiple turns and GPU generation are outside the qualified scope.

## Build the artifact

Install the release’s `hf-infget` wheel into your command environment. Create a separate Linux build environment with the distro Python and install the reference and ONNX dependencies there.

```sh
/usr/bin/python3 -m venv .qwen35-build
.qwen35-build/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
.qwen35-build/bin/pip install transformers==5.5.0 tokenizers==0.22.2 onnx==1.19.0 onnxruntime==1.32.0
hf-infget build-onnx Qwen/Qwen3.5-2B --python "$PWD/.qwen35-build/bin/python" --output "$PWD/qwen35-2b"
```

The builder rewrites 13 legacy normalization nodes to the standard ONNX RMSNormalization operator before validating the result. It downloads roughly 6.1 GB for the original checkpoint, tokenizer and community conversion. It verifies each input, loads the original BF16 model and compares four prompts inside an offline build worker. The output occupies about 1.55 GB and includes both graphs, their external weights, the tokenizer, a standalone generate.py and a receipt with graph hashes and generated token IDs.

## Run a prompt

Install the following CPU dependencies in the serving environment. The generated directory contains its own runner.

```sh
python -m pip install 'numpy>=1.26,<3' onnxruntime==1.32.0 tokenizers==0.22.2
python ./qwen35-2b/generate.py \
  --prompt 'Answer with only the integer. What is 7 times 8?' --max-new-tokens 6
```

The result contains `"text": "56"` and the generated token IDs. The runner allows up to 64 new tokens within a 512-token total budget. Qualification uses greedy decoding for up to six tokens per prompt. Both closed answers matched the original through the assistant’s end token. All four first tokens matched. The two open-ended continuations shared prefixes of three and two tokens before diverging.

The source revisions are recorded in the receipt. [Source Qwen checkpoint](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) · [INT4 ONNX conversion](https://huggingface.co/onnx-community/Qwen3.5-2B-ONNX-OPT/tree/ed446636739bf426e73c5a00714fd8e010d36c21)

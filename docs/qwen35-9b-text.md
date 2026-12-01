# Qwen3.5-9B text generation on CPU

Rank 59 builds a single-turn text decoder for Qwen3.5-9B. The public conversion takes embeddings as input. The builder adds the ranked checkpoint’s token embedding table to the graph and uses its original tokenizer and plain-text chat template with thinking disabled. The runner carries convolution, recurrent attention and key/value state between tokens.

## Build and run

Install the release’s `hf-infget` wheel into your command environment and prepare a Linux build environment with the distro Python.

```sh
/usr/bin/python3 -m venv .qwen35-9b-build
.qwen35-9b-build/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
.qwen35-9b-build/bin/pip install transformers==5.5.0 onnx==1.19.0 onnxruntime==1.32.0 tokenizers==0.22.2
hf-infget build-onnx Qwen/Qwen3.5-9B --python "$PWD/.qwen35-9b-build/bin/python" --output "$PWD/qwen35-9b"
```

The pinned downloads total about 26.47 GB. Budget about 63 GB of free disk space when the cache, staged inputs and 9.2 GB of output coexist. The build checks six normalization tensors against their ranked source values before assembly. The original text model supplies independent next-token predictions in FP32 using all 427 autoregressive text tensors from the BF16 checkpoint. Both closed-answer fixtures matched through the end token, producing `Paris` and `56`. Its vision component and auxiliary multi-token prediction head are outside the text qualification.

The output includes a standalone runner. Install its three serving dependencies in a separate environment.

```sh
python -m pip install 'numpy>=1.26,<3' onnxruntime==1.32.0 tokenizers==0.22.2
python ./qwen35-9b/generate.py --prompt 'Answer with only the integer. What is 9 times 9?' --max-new-tokens 6
```

On the tested Ryzen 7 2700X, this command returned `81` in 60.4 seconds including process startup and used 7.94 GiB peak resident memory. The runner returns the answer and token IDs. It accepts up to 64 new tokens within a 512-token total budget. The build receipt records the source tensors, prompt IDs, generated IDs and original-model comparisons.

Both repositories are pinned in the build manifest. [Ranked checkpoint](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) · [INT4 decoder](https://huggingface.co/luiszx21/Qwen3.5-9B-ONNX-int4-cpu/tree/41b03913ae36528c37e9a28b24bc9976f19aba6d)

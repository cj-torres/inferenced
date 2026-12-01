# Expand ONNX coverage with shared recipes

`hf-infget` can screen a ranked Hub inventory, build selected models with one of six single-forward recipes and validate published ONNX graphs. The survey uses Hugging Face's 30-day download ranking. Run the overall and ONNX-index surveys to see different portions of the Hub. File listings and model configuration are enough to identify candidates. Run a build to establish execution evidence for a pinned checkpoint. [Hub model listing API](https://huggingface.co/docs/huggingface_hub/package_reference/hf_api#huggingface_hub.HfApi.list_models)

```sh
hf-infget survey --limit 1000 > hub-top-1000.json
hf-infget survey --limit 10000 > hub-top-10000.json
hf-infget survey --limit 10000 --onnx-tag > hub-onnx-top-10000.json
```

Every row includes a rank, immutable revision, task, ONNX file count, and the applicable route when one is available. An existing catalog or tested top-100 path only counts for its recorded revision. The published route selects one graph. A conventional split encoder or decoder file is a component, so its receipt covers that component. The `select_graph` status asks you to choose a file in a repository with multiple plausible graphs.

## Prepare a CPU builder

Use a dedicated Python environment for the native comparison and export. The native compiler loads a supported Transformers architecture from an unsharded `model.safetensors` file, exports one ONNX forward pass and compares eight original-model fixtures. Its text tests exercise single and paired inputs, Unicode, padding and truncation. A published-graph check needs only ONNX and ONNX Runtime. [Transformers Auto Classes](https://huggingface.co/docs/transformers/model_doc/auto) · [ONNX Runtime Python API](https://onnxruntime.ai/docs/api/python/api_summary.html)

```sh
/usr/bin/python3 -m venv .venv-onnx
.venv-onnx/bin/pip install --index-url https://download.pytorch.org/whl/cpu \
  'torch==2.11.0+cpu' 'torchvision==0.26.0+cpu'
.venv-onnx/bin/pip install 'transformers==5.5.0' 'tokenizers==0.22.2' \
  'onnx==1.19.0' 'onnxruntime==1.29.0' 'Pillow==12.1.0' 'sentencepiece==0.2.1'
```

| Reusable recipe | Input | ONNX result |
| --- | --- | --- |
| Text encoder | One string or text pair, up to 32 tokens | Token hidden states |
| Sequence classifier or reranker | One string or text pair, up to 32 tokens | Raw class or relevance logits |
| Token classifier | One string or text pair, up to 32 tokens | Label logits per token |
| Extractive QA | Question and context, up to 32 tokens combined | Start and end logits |
| Image classifier | One image resized by the checkpoint's processor | Class logits |
| Wav2Vec2 CTC | One unpadded 8,000-sample segment at 16 kHz | Frame logits |

The text encoder route returns representations from the underlying model. A managed sentence-embedding recipe supplies the additional pooling, normalization, and retrieval prompts for a qualified checkpoint. [Managed input recipes](automatic-input-recipes.md)

## Build a selected model or a batch

```sh
hf-infget qualify-onnx cross-encoder/ms-marco-MiniLM-L4-v2 \
  --survey hub-top-10000.json --route native \
  --python .venv-onnx/bin/python --output models/minilm-l4

hf-infget qualify-onnx intfloat/multilingual-e5-large \
  --survey hub-top-10000.json --graph onnx/model_qint8_avx512_vnni.onnx \
  --python .venv-onnx/bin/python --output models/e5-large-int8

hf-infget qualify-batch --survey hub-onnx-top-10000.json --route published \
  --limit 150 --workers 2 --max-download-mib 384 \
  --python .venv-onnx/bin/python --output models/published > results.json
```

Use a full commit SHA with `--revision` for a repository outside the survey. The build verifies Git blob IDs or LFS SHA-256s and resolves external tensor files against the same revision. For published graphs with conventional variants it prefers a graph that fits the requested download budget. Each build runs in a Bubblewrap worker with an execution timeout and a memory ceiling. Repeating a batch reuses completed outputs at the same rank and revision. `--after` starts beyond a previous rank.

The portable directory records the loaded signatures, checksums, runtime versions and independent native error where available. A published graph can have a successful CPU session with an unsupported synthetic feed. Its receipt records that separately from a run that produced finite outputs. A native match covers the documented tensor result and tested input range. [ONNX external tensor data](https://onnx.ai/onnx/repo-docs/ExternalData.html)

## Register a generated tensor profile

When inputs and outputs fit the existing bounded tensor transport, a native build emits `contract.json`, `manifest.json`, and `bundle/reference.json`. The reference outputs come from the original Transformers model. Certify and publish as described in the [raw tensor profile procedure](ranked-builds.md#register-a-raw-tensor-profile). Keep each bundle at its final path before certification.

The optional `hf-infget[text-input]` extra builds a tensor request using the qualified tokenizer. With the example profile published and granted to your caller as `minilm-l4`, run:

```sh
hf-infget encode-text models/minilm-l4 --model minilm-l4 \
  --text 'When does the museum open?' --pair 'The museum opens at ten.' \
  > request.json
inference infer minilm-l4 --input request.json
```

Full-resolution image forwards are currently portable artifacts. Registered native packages can use the binary input transport described in the [input contract guide](input-recipes.md). Token grouping, answer span selection, audio decoding and conversation loops belong to callers of the raw recipes.

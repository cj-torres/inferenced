# Call a model with natural inputs or named tensors

A registration identifies a model, its artifacts, and its qualified executions. Each input contract describes one way to call that registration. A natural-input recipe applies the model's tokenizer or media processor, runs its networks, and formats the result. A tensor call runs one named ONNX network and returns its named outputs. Both paths use the same scheduler, worker, and residency pin for a registered package.

```mermaid
flowchart LR
    Request[Registered model and request] --> Choose{Input form}
    Choose -->|Text or media| Prepare[Verified input processor]
    Choose -->|Named tensors| Graph[Selected graph]
    Prepare --> Resident[Resident ONNX worker]
    Graph --> Resident
    Resident -->|Natural recipe| Format[Format task output]
    Resident -->|Graph call| Output[Return named tensors]
```

## Inspect and select an input contract

Run `inference inspect MODEL` or call `models.describe`. The `input_overloads` array lists the available forms. The existing `io` field describes the registration's primary task. Each package tensor entry gives the logical network name, input and output names, dtypes, shapes, and the input-shape limits observed during qualification. A symbolic dimension such as `sequence` has the same size wherever its name appears. Shapes must fit within one qualified set of limits across all inputs. The daemon reads names, shapes, and element types from the ONNX Runtime session during qualification, which also accounts for a particular export's interface. [ONNX Runtime named inputs and outputs](https://github.com/microsoft/onnxruntime/blob/main/docs/python/examples/plot_load_and_predict.py) · [ONNX tensor shape semantics](https://onnx.ai/onnx/repo-docs/IR.html#static-tensor-shapes)

`infer.submit` accepts either form. An explicit `task` selects the intended form. When omitted, a map of named tensors selects tensor execution and a structured text or media input selects the registration's primary task. Use `network` to select a graph in packages with multiple networks. An unknown or ambiguous graph fails before execution. The existing `tensor.submit` and natural task commands remain available.

For example, these two commands use the same registered MiniLM model:

```sh
inference embed all-minilm-l6-v2 --text 'hello'
inference infer all-minilm-l6-v2 --input - <<'JSON'
{
  "model": "all-minilm-l6-v2",
  "network": "model",
  "input": {
    "input_ids":      {"dtype":"int64","shape":[1,3],"values":[101,7592,102]},
    "attention_mask": {"dtype":"int64","shape":[1,3],"values":[1,1,1]},
    "token_type_ids": {"dtype":"int64","shape":[1,3],"values":[0,0,0]}
  }
}
JSON
```

The text request returns a pooled, normalized 384-coordinate vector. The tensor request returns the encoder's per-token hidden states, including the special-token positions. The tensor caller is responsible for choosing meaningful inputs, including valid token IDs. A caller using the Python client can pass the same JSON object as `request` to `api.call('infer.submit', {'request': request, 'idempotency_key': key})` and use `api.wait(job['job_id'])`. Tensor execution requires the caller's `run` permission. Natural tasks retain their existing permissions.

## Send an array as a file

A package graph input can carry a `blob_id` in place of `values`. The file contains contiguous little-endian elements in row-major order, with precisely the byte count implied by `dtype` and `shape`. For example, a caller that already holds preprocessed pixels for an image graph whose input is named `pixel_values` can provide this input to `inference infer`:

```json
{"pixel_values":{"dtype":"float32","shape":[1,3,224,224],"path":"pixels.f32"}}
```

Place that map under the request's `input` field. The CLI uploads the file relative to the request file and substitutes its private blob handle. In Python use `blob = api.upload(path)`, submit the same tensor with `"blob_id": blob`, then release the caller's reference with `api.call('input.release', {'blob_id': blob})`. An accepted job keeps its own reference until completion. Use the names and tested shapes reported for the specific model. A JPEG or PNG belongs in a natural image request.

## Qualification and limits

Preparation records the ONNX signature of eligible networks as part of each local execution certificate. It binds the metadata to the model, graph and sealed artifacts. The worker confirms its live signature before a tensor run. A tensor request carries dense row-major `float32` or exactly representable JSON `int64` values. The transport accepts up to 16 named inputs or outputs and ranks 1 through 8. The serialized request must fit in 256 KiB. Inline arrays have a limit of 131,072 elements per tensor and 1 MiB of numerical input data. Package graphs accept up to 16 MiB of numerical data across inline and uploaded inputs. Graph outputs use inline values and have an aggregate limit of 131,072 elements and 1 MiB of numerical data.

Graphs with unsupported types, outputs whose sizes cannot be bounded from the inputs, or a minimum size exceeding the transport limits have no advertised tensor overload. For a package prepared with an earlier release, install the matching worker and run `inference revalidate MODEL_ID --device cpu` using the immutable ID from `inference inspect`. Legacy tensor registrations retain their existing bounded contracts. A legacy text-only broker profile must be prepared as a current model package to gain this interface. A standalone ONNX graph with its own tensor contract and reference fixtures can also enter through the raw profile certification and publication path. [Register a raw tensor profile](ranked-builds.md#register-a-raw-tensor-profile)

## Recipe families

The optional downloader builds the verified standard text-embedding recipes from pinned Hugging Face files. Other classes can use the same design when their preprocessing and output semantics can be described and independently tested. New model formats need a qualified implementation for those operations. The existing generation shortcuts retain their bounded decoding. Applications that use individual graph calls own the decoding loop. Conversation state, turn-taking, and tool execution belong to the caller. [Automatic input recipes](automatic-input-recipes.md)

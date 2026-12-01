# Install a model from the ONNX catalog

The optional `hf-infget` package contains a small, versioned list of model IDs. Each entry pins the upstream source commit, recipe, task, local name and execution target. GitHub can host the code and catalog while Hugging Face hosts the checkpoint. Installing the daemon or listing the catalog downloads no model weights.

| Model ID | Model class | Recipe | Local name | Target |
| --- | --- | --- | --- | --- |
| `google/siglip2-base-patch16-224` | Image–text scoring | `siglip2-pillow.v1` | `siglip2-score` | CPU |

The entry uses Google's 1.5 GB source checkpoint at commit `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2`. A separate reference worker runs the original model, exports ONNX and exits. The serving worker verifies the graph, tokenizer, image tensors, embeddings and scoring output against the reference before registration. Subsequent scoring uses ONNX Runtime, Pillow and Tokenizers. [Pinned source](https://huggingface.co/google/siglip2-base-patch16-224/tree/75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2)

## Install the optional tools

Run these commands from the checkout after setting up the [user service](inferenced-0.4.md).

```bash
base="$HOME/.local/share/inferenced"
python3 -m venv "$base/downloader"
"$base/downloader/bin/python" -m pip install ./packages/inference-client ./packages/hf-infget
"$base/downloader/bin/hf-infget" catalog
```

The catalog command prints JSON and works without a running service or network. To prepare the listed model, install its serving dependencies in the service environment and its optional export dependencies in a separate CPU environment.

```bash
"$base/venv/bin/python" -m pip install ./packages/inference-client '.[cpu,vision]' 'onnx>=1.17,<2'
python3 -m venv "$base/reference"
"$base/reference/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.11.0' 'torchvision==0.26.0'
"$base/reference/bin/python" -m pip install 'transformers==5.5.0' 'pillow==12.1.0' 'onnx==1.19.0' 'onnxscript==0.7.2'
```

Add a top-level `reference_runtime` object to the service's existing `config.json` in `${XDG_CONFIG_HOME:-$HOME/.config}/inferenced`. The value below illustrates an installation under `/home/alex`. Replace both paths with the absolute paths for your environment.

```json
{
  "python": "/home/alex/.local/share/inferenced/reference/bin/python",
  "roots": ["/home/alex/.local/share/inferenced/reference"]
}
```

This JSON object is the value of `reference_runtime`. Restart the service with `systemctl --user restart inferenced-04.service`. The exporter can reserve up to 14 GiB of RAM. Allow disk space for the downloaded checkpoint, staged copy, exported graph and sealed package.

## Download, qualify and register

```bash
socket="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/inferenced-0.4/inference.sock"
"$base/downloader/bin/hf-infget" --socket "$socket" install google/siglip2-base-patch16-224
"$base/venv/bin/inference" --socket "$socket" models
```

The downloader checks the service's recipe, target and reference-worker configuration before resolving the immutable Hub inventory. It transfers the assets the daemon requests. The daemon runs preparation offline and publishes the name only after successful CPU qualification. An existing name bound to another package causes a conflict.

Progress and errors include an `import_id`. Reuse that ID with `hf-infget --socket "$socket" status IMPORT_ID` or `hf-infget --socket "$socket" resume IMPORT_ID` after an interrupted transfer or lost connection. If a worker stage fails, correct the cause and resume before the original job deadline. The journal preserves the pin, requested recipe, verified source set and registration key. A fresh `install` starts a new operator request. A successful install releases the source-session slot. The package store retains inputs for recovery and revalidation.

## Adding a catalog entry

Add a row to `packages/hf-infget/hf_infget/catalog.json` after exercising an exact source commit and task through a compatible daemon recipe. Use `inference recipes` to inspect the recipes installed on a running daemon. Catalog metadata cannot provide preprocessing, an exporter or an execution certificate. A different architecture or unsupported input contract needs a recipe and numerical verification before it can receive an entry.

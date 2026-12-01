# inferenced

`inferenced` is a Linux daemon for registering models and running inference locally with ONNX Runtime. An application submits a job over a Unix socket. The daemon checks which models the caller may use, starts or reuses a worker, and returns the result with its execution provider. Models can stay resident between jobs.

This repository contains the **0.4.2rc1 ONNX-only release candidate**. A fresh installation starts with an empty registry. Model weights, GPU libraries, exporters and download tools are installed separately as needed.

## Start on CPU

Use Linux with Python 3.12+, Bubblewrap and a systemd user manager with cgroup v2 delegation. From this checkout:

```sh
venv="$HOME/.local/share/inferenced/venv"
python3 -m venv "$venv"
"$venv/bin/python" -m pip install ./packages/inference-client '.[cpu]'
```

The [installation guide](docs/inferenced-0.4.md) walks through creating a private configuration and starting the service. For a first inference, use its generated ONNX example. Sending the tensor `[1, 2, 3, 4]` returns `[11.25, 0.5, 12.0]` and a CPU execution receipt.

## Choose the components you need

| Component | When to install it |
| --- | --- |
| `packages/inference-client` | An application needs the socket API. Its only runtime dependency is Python. |
| `inferenced` | The host needs the supervisor, model registry and `inference` CLI. The base package depends on the SDK and JSON Schema validation. |
| `inferenced[cpu]` | A worker needs NumPy and CPU ONNX Runtime for tensor inference. |
| `inferenced[cpu,vision]` | A CPU worker needs the lightweight SigLIP2 processor or you want to run the Nyx example. This adds Pillow and Tokenizers. |
| `packages/hf-infget` | An operator wants the optional model catalog and Hugging Face downloads. Install the downloader in a separate environment. |

An ONNX graph defines tensor computations. A recipe defines how to turn a prompt, image or audio clip into those tensors and how to interpret the output. A single recipe can serve multiple model checkpoints when their contracts match. Each registration still needs evidence for its specific weights, processor and target. Export and reference environments may require PyTorch or Transformers during preparation.

For available installations and pinned sources, see the [model catalog](docs/catalog.md). The [model support guide](docs/model-support.md) describes the recipes. [Image model compatibility](docs/image-models.md) covers SigLIP2 scoring, a reproducible Nyx sprite example, and the outstanding work on FLUX.

## Build and test

Use a Python 3.12+ virtual environment and a C compiler on Linux.

```sh
python -m pip wheel --no-deps --wheel-dir wheelhouse . ./packages/inference-client ./packages/hf-infget
python -m pip install ./packages/inference-client '.[test]'
python -m pytest -q
```

The daemon accepts local packages and pinned assets from acquisition clients. Anyone hosting these source files can use a Git repository for recipes and manifests and keep the weights at their upstream model hosts. See the [package lifecycle specification](specs/0.4/README.md) for preparation, validation and registration, and the [third-party notices](THIRD_PARTY_NOTICES.md) for dependency and model attribution.

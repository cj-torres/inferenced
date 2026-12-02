# inferenced

`inferenced` is a Linux service for registering ONNX models and running jobs over a Unix socket. It keeps models resident between requests, controls which callers may use them, and reports where each job ran.

**Install the daemon once. Choose model support as you go.** In 0.4.2rc6 the base wheel contains the supervisor, registry, protocol and recipe descriptions. The optional `hf-infget` client installs the implementation and dependencies for the model class you request, then prepares and registers the model. Weights stay at their upstream model host until you select a model.

## Install the service

Use Linux with Python 3.12+, Bubblewrap and a systemd user manager with cgroup v2 delegation. Run these commands from the checkout to install and start the service.

```sh
venv="$HOME/.local/share/inferenced/venv"
python3 -m venv "$venv"
"$venv/bin/python" -m pip install ./packages/inference-client .
"$venv/bin/inferenced-init"
units="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
mkdir -p "$units"
cp -n "$venv/share/inferenced/inferenced-04.service" "$units/"
systemctl --user daemon-reload
systemctl --user enable --now inferenced-04.service
"$venv/bin/inference" status
```

You can also install from the versioned client and daemon wheels on a GitHub Release. The same initializer and systemd unit ship with the daemon wheel. The [installation guide](docs/inferenced-0.4.md) covers both routes and a first inference with a small generated ONNX graph.

## Install a model

Install the optional catalog client. From a checkout, build the release's recipe wheels into a local directory for this command. A published GitHub Release supplies the same wheels automatically.

```sh
"$venv/bin/python" -m pip install ./packages/inference-client ./packages/hf-infget
"$venv/bin/python" -m pip wheel --no-deps -w wheelhouse packages/inferenced-recipe-*/
"$venv/bin/hf-infget" catalog
"$venv/bin/hf-infget" install qwen --wheelhouse "$PWD/wheelhouse"
"$venv/bin/inference" generate qwen3-vl-2b-instruct --text 'What is two plus two?' --max-new-tokens 8 --device cpu
```

Examples from the CPU catalog

| Shortcut | Pinned model | Installs |
| --- | --- | --- |
| `qwen` | Qwen3-VL-2B-Instruct | Qwen3-VL CPU inference and export environments for text, image and short-video prompts |
| `siglip2` | Google SigLIP2 base, patch 16, 224 pixels | SigLIP2 image–text scoring environments, with lightweight ONNX Runtime, Pillow and Tokenizers serving |
| `whisper` | Whisper large-v3-turbo | Whisper CPU transcription and export environments |
| `minilm` | all-MiniLM-L6-v2 | Text embeddings using attention-mask mean pooling |
| `bge-small` | BGE-small-en-v1.5 | Text embeddings using the first token, with an instruction for retrieval queries |

For Qwen3.8-27B, `hf-infget build-onnx Qwen/Qwen3.8-27B` prepares a standalone CPU bundle for text and image prompts. The build needs a dedicated environment and output directory. [Qwen3.8 setup and tool-selection test](docs/qwen38-onnx.md)

The catalog also includes Qwen3‑0.6B and GPT‑2 text generation, masked-token scoring, rerankers, multilingual embeddings, CLIP image retrieval, ViT class scoring, DINOv2 embeddings and CLAP audio–text scoring. Multiple checkpoints can reuse one worker wheel. For example, `hf-infget install qwen3-0.6b --wheelhouse "$PWD/wheelhouse"` registers the text model as `qwen3-0.6b-greedy`.

The model coverage guide shows what selected checkpoints can do, how to install them, and which builds run as standalone ONNX tools. [Model coverage](docs/model-coverage.md)

The release contains 56 catalog shortcuts across 53 repositories and nine optional worker wheels. The daemon recognizes 52 recipe IDs, including the legacy SigLIP2 processor. A shortcut selects a specific checkpoint, recipe, task and device. Every installation still runs local qualification. Another model using an installed class reuses its environments. Raw tensor clients can install the base `cpu` extra for NumPy and ONNX Runtime.

See the [catalog](docs/catalog.md) for pinned revisions, resource requirements, local wheels and recovery, and the [recipe guide](docs/model-support.md) for supported inputs. The [image compatibility guide](docs/image-models.md) includes the Nyx sprite example and the status of the FLUX conversion.

A registered package can accept both its natural inputs and named tensors for qualified ONNX networks. Use `inference inspect MODEL` to see the input contracts available for that registration. [Calling a model with text, media or tensors](docs/input-recipes.md)

Use `hf-infget qualify-onnx` with a repository ID and commit SHA to export or check a selected checkpoint using a shared recipe. [Qualify an ONNX checkpoint](docs/onnx-coverage.md)

## Desktop applications

- [LOA](https://github.com/cj-torres/LOA) exposes the daemon’s model and inference operations as MCP tools. Its semantic tools call Semantic Engine.
- [Semantic Engine](https://github.com/cj-torres/semantic-engine) uses the Python client to request embeddings for document passages, notes and search queries.
- [Ridulian](https://github.com/cj-torres/ridulian) brings directory-scoped search to Nemo, the Cinnamon file manager. Its desktop client calls Semantic Engine’s directory index service, which requests embeddings from the user’s InferenceD instance.

## Build and test

Use a Python 3.12+ virtual environment and a C compiler on Linux.

```sh
python -m pip wheel --no-deps -w wheelhouse . packages/*/
python -m pip install ./packages/inference-client '.[test]'
python -m pytest -q
```

The GitHub workflow builds and tests the wheels. Pushing a matching version tag such as `v0.4.2rc6` publishes those wheels as release assets after the checks pass. Model weights stay outside Git. [Package lifecycle](specs/0.4/README.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)

## Memory limits

Fresh user installations set the broker RAM ceiling and systemd MemoryMax to 32 GiB. Existing installations retain their explicit operator settings. To inspect a model’s certified load estimate, headroom and current limits, use `inference --json inspect -- MODEL`. A resource refusal identifies the limiting setting or temporary pressure. The scheduler can unload idle workers when RAM or device memory runs low. Device budgets are configured per accelerator.

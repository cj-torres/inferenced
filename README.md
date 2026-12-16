# InferenceD

`inferenced` is a Linux service for registering ONNX models and running jobs over a Unix socket. It keeps models resident between requests, controls which callers may use them, and reports where each job ran.

The base wheel provides the daemon, registry and recipe definitions. Install `hf-infget` to add a supported model. It installs the worker dependencies for that model, downloads the selected source files, and asks the daemon to prepare and register it.

## Install the service

Use Linux with Python 3.12 or newer, Bubblewrap and a systemd user manager with cgroup v2 delegation. Run these commands from the checkout to install and start the service.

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

The installation guide covers release wheels, a CPU tensor example, and memory limits. [Service installation guide](docs/inferenced-0.4.md)

## Settings

Run `"$venv/bin/inference" config` to see the saved settings and defaults.
Use `"$venv/bin/inference" config --help` to browse the controls by task.

```sh
"$venv/bin/inference" config get max-sessions
"$venv/bin/inference" config set max-sessions 4 --dry-run
"$venv/bin/inference" config set max-sessions 4
"$venv/bin/inference" config reset max-sessions
```

Saved limits apply at the next daemon start. The client socket preference
applies to new connections. See the [settings guide](docs/inferenced-0.4.md#settings)
for memory limits, device budgets and custom services.

## Install a model

Install the optional catalog client. From a checkout, build the release's recipe wheels into a local directory for this command. A published GitHub Release supplies the same wheels automatically.

```sh
"$venv/bin/python" -m pip install ./packages/inference-client ./packages/hf-infget
"$venv/bin/python" -m pip wheel --no-deps -w wheelhouse packages/inferenced-recipe-*/
"$venv/bin/hf-infget" catalog
"$venv/bin/hf-infget" install qwen --wheelhouse "$PWD/wheelhouse"
"$venv/bin/inference" generate qwen3-vl-2b-instruct --text 'What is two plus two?' --max-new-tokens 8 --device cpu
```

Use the catalog guide to find model shortcuts, registered names, resource requirements, and recovery steps. The coverage guide lists tasks and standalone ONNX builds, including Qwen3.8-27B. [Catalog guide](docs/catalog.md) · [Model coverage](docs/model-coverage.md) · [Qwen3.8-27B build](docs/qwen38-onnx.md)

Use `inference inspect MODEL` to see the input contracts for a registration. These can include natural inputs such as text or an image and named tensor inputs for its qualified ONNX networks. To export and check a specific checkpoint, use `hf-infget qualify-onnx` with its repository ID and commit SHA. [Input contracts](docs/input-recipes.md) · [ONNX qualification](docs/onnx-coverage.md)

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

GitHub Actions builds and tests the wheels on branch pushes. A version-tagged release requires every published wheel to match the tag. Model weights stay outside Git. [Package lifecycle](specs/0.4/README.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)

The [embedding benchmark](tools/BENCHMARKS.md) checks two ONNX workers, Ridulian file discovery and Semantic Engine retrieval. Run it on a local VM or open the Embedding benchmarks workflow for CPU timings and raw samples.

## Memory limits

See the service guide for the default RAM budget, model load estimates, and idle worker eviction. [Memory limits and diagnostics](docs/inferenced-0.4.md#memory-limits)

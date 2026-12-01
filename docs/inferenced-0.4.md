# Install and run the user service

Use a Linux system with Python 3.12 or later, Python virtual environments, Bubblewrap at `/usr/bin/bwrap`, and a systemd user manager with delegated cgroup-v2 memory and process controllers. CPU inference requires a compatible ONNX Runtime wheel. The CPU runtime and the model files are selected separately.

## Install from GitHub Release wheels

For the 0.4.2rc2 release, obtain `inference_client-0.4.2rc2-py3-none-any.whl` and `inferenced-0.4.2rc2-py3-none-any.whl` in the same directory. Add `hf_infget-0.4.2rc2-py3-none-any.whl` if you want the model shortcuts. With GitHub CLI, the following command downloads those three files once the tag has been published.

```sh
gh release download v0.4.2rc2 --repo cj-torres/inferenced --dir wheels \
  --pattern 'inference_client-*.whl' --pattern 'inferenced-*.whl' --pattern 'hf_infget-*.whl'
venv="$HOME/.local/share/inferenced/venv"
python3 -m venv "$venv"
"$venv/bin/python" -m pip install wheels/inference_client-*.whl wheels/inferenced-*.whl wheels/hf_infget-*.whl
"$venv/bin/inferenced-init"
```

Continue with **Start and check the service** below. Both the initializer and the systemd unit are included in the daemon wheel. Installing a recipe through the [catalog](catalog.md) also installs its worker dependencies.

## Install from the checkout

From the repository root, install the service and its matching client in a separate environment. The example unit uses the virtual environment path below.

```bash
venv="$HOME/.local/share/inferenced/venv"
python3 -m venv "$venv"
"$venv/bin/python" -m pip install ./packages/inference-client '.[cpu]'
```

To build distributable wheels from this same source instead:

```bash
"$venv/bin/python" -m pip wheel --no-deps --wheel-dir wheelhouse . ./packages/inference-client
```

Choose a new empty service for your own models, or initialize it with the example below. For an empty service, run:

```bash
"$venv/bin/python" tools/init_user_config.py
```

Initialization uses the calling Unix UID and the Python environment running the command. It creates `config.json`, `broker.json` and `registry.json` under `$XDG_CONFIG_HOME/inferenced` (default `~/.config/inferenced`). Existing settings are preserved. An identical invocation can be repeated safely. A fresh install grants this user model administration and starts with an empty list of allowed legacy profiles. The private package store lives in `$XDG_DATA_HOME/inferenced/store`; broker state lives in `$XDG_STATE_HOME/inferenced/broker`.

## Optional first inference with a generated ONNX model

For a fresh configuration, the following commands create a small affine layer, check its CPU output against NumPy, and authorize that one model for the current UID. Run these commands in place of the empty initialization above. Keep the bundle in its generated location for the life of the example.

```bash
"$venv/bin/python" -m pip install 'onnx>=1.17,<2'
demo="${XDG_DATA_HOME:-$HOME/.local/share}/inferenced/affine-demo"
"$venv/bin/python" tools/build_broker_fixture.py "$demo"
"$venv/bin/python" tools/init_user_config.py --example-registry "$demo/registry.json"
```

## Start and check the service

```bash
unitdir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
mkdir -p "$unitdir"
cp -n "$venv/share/inferenced/inferenced-04.service" "$unitdir/"
systemctl --user daemon-reload
systemctl --user enable --now inferenced-04.service
socket="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/inferenced-0.4/inference.sock"
"$venv/bin/inference" --socket "$socket" status
"$venv/bin/inference" --socket "$socket" models
```

An existing unit with this name retains its current configuration. Check its executable and configuration with `systemctl --user cat inferenced-04.service` before starting it. Check `containment.contained` in the status response. A delegated Linux installation reports `true`. Startup diagnostics are available with `journalctl --user -u inferenced-04.service`.

If you selected the example, submit one tensor from the installed Python client. Run this command with the same shell variables as above:

```bash
"$venv/bin/python" - "$socket" <<'PY'
import secrets
import sys
from inference_client import API

request = {
    "model": "affine-demo",
    "input": {"x": {"dtype": "float32", "shape": [1, 4], "values": [1, 2, 3, 4]}},
    "schedule": {"device": "cpu"},
    "timeout_ms": 60000,
}
with API(sys.argv[1]) as client:
    job = client.call("tensor.submit", {"request": request, "idempotency_key": secrets.token_hex(16)})
    try:
        result = client.wait(job["job_id"], timeout=75)
        print(result["outputs"]["y"], result["receipt"]["placement"])
    finally:
        client.call("job.release", {"job_id": job["job_id"]})
PY
```

The output tensor has shape `[1, 3]` and values `[11.25, 0.5, 12.0]`. The receipt identifies the CPU execution. The model is constructed and checked locally. The service opens worker processes with Bubblewrap and contains them using its delegated service cgroup.

## Storage and stopping

`inference.sock` serves model and job requests. The adjacent operator socket, `control.sock`, handles preparation and registration. The service checks peer credentials. Large ONNX payloads occupy disk in the per-user package store. Running a model can also require a separately configured compatible worker environment and sufficient system or device memory.

Use `systemctl --user stop inferenced-04.service` to stop the daemon or `systemctl --user disable --now inferenced-04.service` to disable startup. Keep the config, broker state, package store and any external bundles together when moving or backing up an installation. Stop the service before copying mutable state.

# Install and run the user service

Use a Linux system with Python 3.12 or later, Python virtual environments, Bubblewrap at `/usr/bin/bwrap`, and a systemd user manager with delegated cgroup-v2 memory and process controllers. CPU inference requires a compatible ONNX Runtime wheel. The CPU runtime and the model files are selected separately.

## Install from the checkout

Install the daemon and client from the repository root. The supplied systemd unit uses this virtual environment path.

```bash
venv="$HOME/.local/share/inferenced/venv"
python3 -m venv "$venv"
"$venv/bin/python" -m pip install ./packages/inference-client '.[cpu]'
```

To build distributable wheels from this same source instead:

```bash
"$venv/bin/python" -m pip wheel --no-deps --wheel-dir wheelhouse . ./packages/inference-client
```

Initialize an empty registry with the command below, or follow the optional affine example before starting the service.

```bash
"$venv/bin/inferenced-init"
```

Initialization uses the calling Unix UID and the Python environment running the command. It creates `config.json`, `broker.json` and `registry.json` under `$XDG_CONFIG_HOME/inferenced` (default `~/.config/inferenced`). An identical invocation is safe to repeat. If initialization reports existing settings, keep using that configuration. A fresh install grants this user model administration and starts with an empty list of allowed legacy profiles. The private package store lives in `$XDG_DATA_HOME/inferenced/store`; broker state lives in `$XDG_STATE_HOME/inferenced/broker`.

## Optional first inference with a generated ONNX model

For a fresh configuration, the following commands create a small affine layer, check its CPU output against NumPy, and authorize that one model for the current UID. Run these commands in place of the empty initialization above. Keep the bundle in its generated location for the life of the example.

```bash
"$venv/bin/python" -m pip install 'onnx>=1.17,<2'
demo="${XDG_DATA_HOME:-$HOME/.local/share}/inferenced/affine-demo"
"$venv/bin/python" tools/build_broker_fixture.py "$demo"
"$venv/bin/inferenced-init" --example-registry "$demo/registry.json"
```

## Install from GitHub Release wheels

When a matching GitHub Release is available, download the daemon and client wheels for the same release into an empty directory. The example uses the `v0.4.2rc6` tag. Add the matching `hf_infget` wheel if you want the catalog CLI.

```sh
gh release download v0.4.2rc6 --repo cj-torres/inferenced --dir wheels \
  --pattern 'inference_client-*.whl' --pattern 'inferenced-*.whl'
venv="$HOME/.local/share/inferenced/venv"
python3 -m venv "$venv"
"$venv/bin/python" -m pip install wheels/inference_client-*.whl wheels/inferenced-*.whl
"$venv/bin/inferenced-init"
```

The daemon wheel includes the initializer and systemd unit. Continue with [starting the service](#start-and-check-the-service). The [catalog guide](catalog.md) covers optional model workers.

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

## Settings

Run these commands in the installed virtual environment. If it is not on
your `PATH`, replace `inference` with `"$venv/bin/inference"`.

Start with `inference config` or `inference config list`. The display groups
saved limits by task and identifies defaults. For explanations of all keys
run `inference config --help`. Inspect one value with `get` and use `set` or
`reset` to change it. Add `--dry-run` to preview the proposed value. Add
`--json` for scripts, or `--format plain` for a readable report in a pipe.

| Setting | Example | Takes effect |
| --- | --- | --- |
| Number of resident workers | `inference config set max-sessions 4` | Next daemon start |
| Broker RAM budget | `inference config set memory-bytes 16G` | Next daemon start |
| Idle timeout | `inference config set idle-seconds 900` | Next daemon start |
| Pending broker data | `inference config set queue-bytes 16M` | Next daemon start |
| SDK socket preference | `inference config reset client-socket` | Next connection |

The broker accepts whole numbers. Sizes accept bytes or binary `K`, `M`, `G`
and `T` suffixes.
The CPU thread count is fixed at two. Access grants, executable paths and
other deployment controls stay with the installer or operator.

### Saved limits and accelerators

```bash
inference config get device-budget
inference config set device-budget 8G --device ID --dry-run
inference config reset idle-seconds
```

Replace `ID` with the exact device identifier shown by the first command.
Removing a device budget with `reset device-budget --device ID` can make that
accelerator unavailable for admission. A budget alone does not qualify a model.

Run these commands as the owner and configured operator of the per-user
service. They need no system administrator privileges. The CLI checks the
running user unit for a custom `--config` path and otherwise uses
`${XDG_CONFIG_HOME:-$HOME/.config}/inferenced/config.json`. For a stopped
custom installation or a different unit, explicitly select the file with
`inference config --config /path/to/config.json list`. Use the same option
with `get`, `set` and `reset`. Check the reported broker path before saving.
The CLI validates the broker document, preserves unrelated keys and publishes
it atomically. Keep the files and their directory writable only by their owner.

No command restarts the daemon. When running jobs and pins can be interrupted,
apply saved limits with `systemctl --user restart inferenced-04.service` or
restart the matching custom daemon. A preview validates the input without
testing whether the running service can accept it. Use `reset` to remove a
saved override and restore the broker default. The [memory limits](#memory-limits)
section explains how the broker and systemd interact.

### Choose the client socket

```bash
inference config set client-socket "$XDG_RUNTIME_DIR/inferenced-0.4/inference.sock"
inference config get client-socket
inference config reset client-socket
```

The Python SDK and CLI check the explicit socket, then `INFERENCE_SOCKET`,
then `${XDG_CONFIG_HOME:-$HOME/.config}/system-inference/client.json`.
Reset the preference to restore automatic discovery when one socket is
available. This preference selects a connection. It does not relocate a
daemon or select a broker file to edit.

## Memory limits

The default broker RAM budget and systemd `MemoryMax` are both 32 GiB. The lower ceiling applies. Check the saved broker value with `inference config get memory-bytes` and the unit ceiling with `systemctl --user show inferenced-04.service -p MemoryMax`. Setting `memory-bytes` changes the broker budget only. The CLI leaves systemd settings alone.

Custom limits in existing installations are preserved. Use `inference --json inspect -- MODEL` to see a model's certified load estimate and current headroom. The scheduler can unload idle workers under RAM or accelerator pressure. Device-memory limits are configured per accelerator.

## Storage and stopping

`inference.sock` serves model and job requests. The adjacent operator socket, `control.sock`, handles preparation and registration. The service checks peer credentials. Large ONNX payloads occupy disk in the per-user package store. Running a model can also require a separately configured compatible worker environment and sufficient system or device memory.

Use `systemctl --user stop inferenced-04.service` to stop the daemon or `systemctl --user disable --now inferenced-04.service` to disable startup. Keep the config, broker state, package store and any external bundles together when moving or backing up an installation. Stop the service before copying mutable state.

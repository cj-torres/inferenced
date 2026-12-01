"""Build ONNX artifacts from reviewed file inventories without changing the daemon registry."""
import fcntl
import hashlib
from importlib.resources import files
import json
import os
from pathlib import Path
import stat
import subprocess
import tempfile

from inference_client import Fault


CUSTOM_WORKERS = {
    "adetailer-yolo": "detection_worker.py",
    "chronos-forecast": "forecast_worker.py",
    "gptoss-cpu-int4": "gptoss_worker.py",
    "kokoro-tts": "kokoro_worker.py",
    "kronos-tokenizer": "kronos_worker.py",
    "minimax-video-vae": "minimax_vae_worker.py",
    "omnivoice": "omnivoice_worker.py",
    "pulsevad": "pulse_worker.py",
    "transformers-forward": "forward_worker.py",
    "qwen-genai-int4": "qwen_genai_worker.py",
    "qwen38-genai-int4": "qwen_vl_int4.py",
    "qwen3vl-genai-int4": "qwen_vl_int4.py",
    "qwen3-tts": "qwen_tts_worker.py",
    "qwen35-9b-text-int4": "qwen35_9b_worker.py",
    "qwen35-text-int4": "qwen35_worker.py",
    "whisperkit-tiny-en": "whisperkit_worker.py",
    "unlimited-ocr": "unlimited_ocr_worker.py",
    "wespeaker": "speaker_worker.py",
    "z-image": "zimage_worker.py",
    "xtts-synthesis": "xtts_worker.py",
}


# Additional release-owned files needed by an offline recipe.
WORKER_RESOURCES = {
    "minimax-video-vae": ("minimax_vae_identity.json", "/vae_identity.json"),
    "omnivoice": ("omnivoice_sample.py", "/sampler.py"),
    "qwen3-tts": ("qwen_tts_baseline.json", "/qwen_tts_baseline.json"),
    "unlimited-ocr": ("unlimited_ocr_run.py", "/ocr_runtime.py"),
    "z-image": ("zimage_reference.json", "/zimage_reference.json"),
}


def snapshot():
    return json.loads(files("hf_infget").joinpath("ranked_builds.json").read_text())


def select_model(models, selector):
    for row in models:
        if selector in (row["repository"], str(row["rank"])):
            return row
    raise Fault("NEEDS_INPUT", "Use the repository ID or rank from hf-infget builds")


def coverage_level(row):
    proof = row.get("verification", {})
    if proof.get("daemon") == "catalog":
        return "daemon_shortcut"
    if proof.get("daemon") == "tensor":
        return "daemon_tensor"
    if proof.get("standalone_graphs"):
        return "standalone_onnx"
    if row.get("build"):
        return "build_unverified"
    return "needs_adapter_or_access"


def describe(row, catalog):
    plan = row.get("build")
    return {
        **{k: row[k] for k in ("rank", "repository", "revision", "downloads", "pipeline_tag", "architecture")},
        "coverage": coverage_level(row),
        "build_scope": plan.get("scope") if plan else None,
        "build_method": plan["method"] if plan else None,
        "verification": row.get("verification", {}),
        "download_bytes": (sum(f[1] for f in plan["files"])
                           + sum(f[1] for src in plan.get("companion_sources", []) for f in src["files"])
                           + sum(f[1] for f in plan.get("reference_code", {}).get("files", [])))
                          if plan else None,
        "fp32_parameter_bytes": plan.get("fp32_parameter_bytes") if plan else None,
        "blocked_reason": row.get("blocked_reason"),
        "remaining_work": row.get("remaining_work"),
        "daemon_shortcuts": [e["name"] for e in catalog if (e["repository"], e["revision"]) == (row["repository"], row["revision"])],
    }


def fetch_assets(row, target, cache_dir, *, token=None):
    from huggingface_hub import hf_hub_download

    for name, size, checksum in row["build"]["files"]:
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise Fault("INTEGRITY_MISMATCH", "Invalid relative path in the build recipe")
        src = hf_hub_download(row["repository"], name, revision=row["revision"], cache_dir=cache_dir, **({"token": token} if token is not None else {}))
        dest = target / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Git records blob SHA-1 for small files and raw SHA-256 for LFS assets.
        digest = hashlib.sha256() if len(checksum) == 64 else hashlib.sha1(f"blob {size}\0".encode())
        with open(src, "rb") as reader, dest.open("xb") as writer:
            while block := reader.read(4 * 1024 * 1024):
                digest.update(block)
                writer.write(block)
        if dest.stat().st_size != size or digest.hexdigest() != checksum:
            raise Fault("INTEGRITY_MISMATCH", "Pinned source bytes failed verification for " + name)


def fetch_reference_code(spec, dest, cache_dir=None):
    from urllib.request import urlopen
    from huggingface_hub import constants

    revisions = {"AydinAdnan/PulseVAD": "af25e79d66830a3fee74541812721f6158fc92b5",
                 "hexgrad/kokoro": "dfb907a02bba8152ca444717ca5d78747ccb4bec",
                 "shiyu-coder/Kronos": "67b630e67f6a18c9e9be918d9b4337c960db1e9a",
                 "pyannote/pyannote-audio": "853b2ab42c3ccd9ec898459d0ad24adc65167b3d"}
    if spec["revision"] != revisions.get(spec["repository"]):
        raise Fault("INTEGRITY_MISMATCH", "Unknown reference code revision")
    cache = Path(cache_dir or constants.HF_HUB_CACHE) / "inferenced-reference-code"
    cache.mkdir(parents=True, exist_ok=True)
    for name, size, sha in spec["files"]:
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise Fault("INTEGRITY_MISMATCH", "Invalid reference source path")
        blob = cache / sha
        data = blob.read_bytes() if blob.is_file() and blob.stat().st_size == size else b""
        if hashlib.sha256(data).hexdigest() != sha:
            if constants.HF_HUB_OFFLINE:
                raise Fault("NEEDS_INPUT", "The pinned reference file is absent from the offline cache: " + name)
            url = f"https://raw.githubusercontent.com/{spec['repository']}/{spec['revision']}/{name}"
            with urlopen(url, timeout=45) as response:
                data = response.read(size + 1)
            if len(data) != size or hashlib.sha256(data).hexdigest() != sha:
                raise Fault("INTEGRITY_MISMATCH", "Reference source does not match the reviewed file")
            with tempfile.NamedTemporaryFile(dir=cache, delete=False) as pending:
                try:
                    pending.write(data)
                    pending.flush()
                    os.replace(pending.name, blob)
                finally:
                    Path(pending.name).unlink(missing_ok=True)
        path = dest / "reference-code" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def worker_prefix(python):
    python = Path(os.path.abspath(python))
    if not python.is_file() or not os.access(python, os.X_OK):
        raise Fault("NEEDS_INPUT", "--python must point to the build environment's Python executable")
    # Support normal Linux venvs with distro Python. Keep the worker offline and
    # give it only the staged assets, its interpreter, and the new output.
    prefix = python.parent.parent
    config = prefix / "pyvenv.cfg"
    if not config.is_file() or not python.resolve().is_relative_to("/usr"):
        raise Fault("NEEDS_INPUT", "Use a dedicated build venv created with /usr/bin/python3")
    if prefix in (Path("/"), Path("/usr"), Path.home()):
        raise Fault("NEEDS_INPUT", "The build interpreter must belong to a dedicated virtual environment")
    return prefix


def run_worker(prefix, source, output, plan):
    args = ["/usr/bin/bwrap", "--die-with-parent", "--unshare-all", "--new-session", "--clearenv",
            "--ro-bind", "/usr", "/usr"]
    for directory in ("/bin", "/lib", "/lib64", "/sbin"):
        if Path(directory).is_symlink():
            args.extend(["--symlink", os.readlink(directory), directory])
    custom = CUSTOM_WORKERS.get(plan["method"])
    resource = WORKER_RESOURCES.get(plan["method"])
    if resource:
        filename, mount = resource
        args.extend(["--ro-bind", str(Path(__file__).with_name(filename)), mount])
    if custom:
        args.extend(["--ro-bind", str(Path(__file__).with_name(custom)), "/recipe.py"])
    names = plan.get("graphs", [])
    if plan["method"] == "transformers-forward":
        names = [plan["architecture"]]
    args.extend(["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
                 "--ro-bind", str(prefix), "/venv", "--ro-bind", str(source), "/source",
                 "--bind", str(output), "/output", "--ro-bind", str(Path(__file__).with_name("build_worker.py")), "/worker.py",
                 "--setenv", "HOME", "/tmp", "--setenv", "USER", "builder", "--setenv", "PATH", "/venv/bin:/usr/bin",
                 "--setenv", "HF_HUB_OFFLINE", "1", "--setenv", "OMP_NUM_THREADS", "2",
                 "--setenv", "MKL_NUM_THREADS", "2", "--chdir", "/tmp",
                 "/venv/bin/python", "-I", "-B", "/worker.py", plan["method"], plan.get("task", ""), *names])
    try:
        subprocess.run(args, stdout=2, check=True,
                       timeout=900 if plan["method"] in {"inspect-onnx", "published-onnx", "transformers-forward"} else None)
    except subprocess.TimeoutExpired as error:
        raise Fault("BUILD_TIMEOUT", "Offline ONNX worker exceeded its build timeout") from error
    except (OSError, subprocess.CalledProcessError) as error:
        raise Fault("BUILD_FAILED", "Offline ONNX build worker failed. See its diagnostics on stderr.") from error


def memory_ceiling():
    """Use the tightest visible physical or cgroup-v2 ceiling on Linux."""
    limits = [os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")]
    root = Path("/sys/fs/cgroup")
    lines = Path("/proc/self/cgroup").read_text().splitlines()
    relative = next((line[3:].lstrip("/") for line in lines if line.startswith("0::")), "")
    current = root / relative
    while current.is_relative_to(root):
        path = current / "memory.max"
        if path.is_file():
            value = path.read_text().strip()
            if value.isdecimal():
                limits.append(int(value))
        current = current.parent
    return min(limits)


def build(row, destination, python, cache_dir=None):
    plan = row.get("build")
    if not plan:
        raise Fault("NEEDS_ADAPTER", row.get("blocked_reason", "No ONNX build route"))
    minimum = plan.get("fp32_parameter_bytes")
    if minimum and minimum > (ceiling := memory_ceiling()):
        raise Fault("INSUFFICIENT_MEMORY", f"The FP32 parameters alone require {minimum} bytes. "
                    f"The visible memory ceiling is {ceiling} bytes.")
    prefix = worker_prefix(python)
    method = plan["method"]
    if method in {"transformers-forward", "published-onnx"}:
        plan = dict(plan)
        row = {**row, "build": plan}
    dest = Path(destination).absolute()
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Serialise publishers of the same name without leaving persistent lock files.
    dir_fd = os.open(dest.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        if os.path.lexists(dest):
            raise Fault("NEEDS_INPUT", "Choose a new output directory")
        with tempfile.TemporaryDirectory(prefix=".inferenced-build-", dir=dest.parent) as temp:
            work = Path(temp)
            source, output = work / "source", work / "output"
            source.mkdir()
            output.mkdir()
            public = method in {"transformers-forward", "published-onnx"}
            if public:
                fetch_assets(row, source, cache_dir, token=False)
            else:
                fetch_assets(row, source, cache_dir)
            if method == "published-onnx":
                additional = published_sidecars(prefix, row, source, output, cache_dir)
                plan["files"] = sorted([*plan["files"], *additional])
            for companion in plan.get("companion_sources", []):
                prefix_name = companion["prefix"]
                if prefix_name in ("", ".", "..") or Path(prefix_name).name != prefix_name:
                    raise Fault("INTEGRITY_MISMATCH", "Invalid companion repository destination")
                subdir = source / prefix_name
                subdir.mkdir()
                fetch_assets({"repository": companion["repository"], "revision": companion["revision"],
                              "build": {"files": companion["files"]}}, subdir, cache_dir)
            if plan.get("reference_code"):
                fetch_reference_code(plan["reference_code"], source, cache_dir)
            if method in {"upstream-onnx", "published-onnx"}:
                for path in source.iterdir():
                    path.rename(output / path.name)
            run_worker(prefix, source, output, plan)
            # Only ordinary files and directories may cross back into the publisher.
            for artifact in output.rglob("*"):
                mode = artifact.lstat().st_mode
                if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
                    raise Fault("BUILD_FAILED", "The worker output includes a nonportable filesystem entry")
            report = json.loads((output / "graph-check.json").read_text())
            if not report.get("graphs"):
                raise Fault("BUILD_FAILED", "The worker did not validate any ONNX graph")
            if plan["method"] in {"chronos-forecast", "kronos-tokenizer", "wespeaker", "pulsevad"}:
                from .tensor_profile import make_profile
                make_profile(output, row, report)
            if method == "transformers-forward":
                from .tensor_profile import make_forward_profile
                make_forward_profile(output, row, report)
            receipt = {"repository": row["repository"], "revision": row["revision"],
                       "method": plan["method"], "source_files": plan["files"], **report}
            if plan.get("companion_sources"):
                receipt["companion_sources"] = plan["companion_sources"]
            if plan.get("reference_code"):
                receipt["reference_code"] = plan["reference_code"]
            if (output / "build-receipt.json").exists():
                raise Fault("BUILD_FAILED", "The worker wrote the reserved build receipt")
            with (output / "build-receipt.json").open("x") as stream:
                stream.write(json.dumps(receipt, indent=2) + "\n")
            (output / "graph-check.json").unlink()
            fcntl.flock(dir_fd, fcntl.LOCK_EX)
            if os.path.lexists(dest):
                raise Fault("NEEDS_INPUT", "Output directory already exists")
            output.rename(dest)
        result = {"directory": str(dest), "repository": row["repository"], "revision": row["revision"],
                  "graphs": list(report["graphs"]), "method": method}
        if public:
            result["verification"] = build_coverage(receipt)
            result["broker_bundle"] = bool(report.get("broker_bundle"))
        return result
    finally:
        os.close(dir_fd)


def published_sidecars(prefix, row, source, output, cache_dir):
    from huggingface_hub import HfApi
    from .coverage import assets_for

    plan = row["build"]
    run_worker(prefix, source, output, {"method": "inspect-onnx", "graphs": plan["graphs"]})
    marker = output / "sidecars.json"
    paths = set(json.loads(marker.read_text())) - {record[0] for record in plan["files"]}
    marker.unlink()
    if not paths:
        return []
    remaining = plan["max_download_bytes"] - sum(record[1] for record in plan["files"])
    api = HfApi(endpoint="https://huggingface.co", token=False)
    records = assets_for(api, row["repository"], row["revision"], paths, remaining)
    fetch_assets({**row, "build": {"files": records}}, source, cache_dir, token=False)
    return records


def build_coverage(receipt):
    if receipt["method"] == "transformers-forward":
        return "native_forward_match"
    if all(record.get("synthetic_run", {}).get("status") == "passed" for record in receipt["graphs"].values()):
        return "synthetic_run"
    return "cpu_session_loaded"

"""Provision one release's optional ONNX workers outside the service process."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from inference_client import Fault


VERSION = "0.4.2rc4"
PACKS = {"siglip2", "qwen3vl", "whisper", "text_embedding", "gte_embedding", "faster_whisper", "masked_lm", "causal_lm", "clap", "ctc_asr", "florence2"}
# GTE's native backbone requires a newer Transformers release. Its dedicated
# runtime installs a different reference extra from the same first-party wheel.
SHARED_WHEELS = {"gte_embedding": "text_embedding", "faster_whisper": "whisper"}
REFERENCE_EXTRAS = {"gte_embedding": "gte-reference", "faster_whisper": "ct2-reference"}
REPOSITORY = "cj-torres/inferenced"
MAX_WHEEL_BYTES = 32 * 1024**2


def owned_directory(path):
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o022:
        raise Fault("UNAUTHORIZED", "Recipe directories must be user-owned and writable only by their owner")


def marker_matches(path, expected):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o022
            or info.st_size > 4096):
        return False
    try:
        return json.loads(path.read_bytes()) == expected
    except (ValueError, UnicodeError):
        return False


def validate_layout(directory):
    for role in ("serve", "reference"):
        runtime = directory / role
        owned_directory(runtime)
        owned_directory(runtime / "bin")
        for path in (runtime / "pyvenv.cfg", runtime / "bin/python"):
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o022:
                raise Fault("RECIPE_CONFLICT", "The installed recipe contains an unexpected interpreter or configuration")
        if not os.access(runtime / "bin/python", os.X_OK):
            raise Fault("RECIPE_CONFLICT", "The installed recipe interpreter is not executable")


def github_wheel(pack, destination):
    filename = f"inferenced_recipe_{pack}-{VERSION}-py3-none-any.whl"
    base = f"https://github.com/{REPOSITORY}/releases/download/v{VERSION}"
    metadata = f"https://api.github.com/repos/{REPOSITORY}/releases/tags/v{VERSION}"
    try:
        request = Request(metadata, headers={"Accept": "application/vnd.github+json"})
        with urlopen(request, timeout=30) as response:
            release = json.loads(response.read(2*1024**2))
        if release["tag_name"] != f"v{VERSION}" or release["draft"]:
            raise ValueError("unexpected release")
        asset, = [a for a in release["assets"] if a.get("name") == filename]
        digest = asset["digest"]
        size = asset["size"]
        if (not re.fullmatch(r"sha256:[a-f0-9]{64}", digest) or type(size) is not int
                or not 0 < size <= MAX_WHEEL_BYTES):
            raise ValueError("missing release checksum")
        with urlopen(f"{base}/{filename}", timeout=60) as response:
            payload = response.read(size + 1)
        if len(payload) != size or "sha256:" + hashlib.sha256(payload).hexdigest() != digest:
            raise Fault("INTEGRITY_MISMATCH", "The recipe wheel does not match the tagged GitHub release asset")
        path = destination / filename
        path.write_bytes(payload)
        return path
    except (HTTPError, URLError, TimeoutError, KeyError, TypeError, ValueError) as error:
        raise Fault("RECIPE_UNAVAILABLE", "Could not verify the recipe wheel from the matching GitHub release. Supply --wheelhouse with the release wheel.", True) from error


def run(command, failure):
    # Keep pip configuration or environment settings from redirecting a worker
    # installation into a global prefix. Signed URLs must stay out of errors.
    env = {**os.environ, "PIP_CONFIG_FILE": os.devnull}
    # pip can launch a second interpreter for --python. It must see only the
    # selected worker, including when the parent CLI runs from a checkout.
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    try:
        result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, env=env, umask=0o077)
    except OSError as error:
        raise Fault("RECIPE_UNAVAILABLE", failure) from error
    if result.returncode:
        raise Fault("RECIPE_UNAVAILABLE", failure)


def role_modules(pack, role):
    modules = ["numpy", "onnx"]
    if pack == "faster_whisper" and role == "reference":
        modules.extend(["ctranslate2", "faster_whisper.feature_extractor"])
    pack = SHARED_WHEELS.get(pack, pack)
    if pack in {"siglip2", "qwen3vl", "whisper", "florence2"}:
        modules.append("PIL.Image")
    if role == "serve":
        modules.extend(["onnxruntime", "jsonschema"])
        if pack != "ctc_asr":
            modules.append("tokenizers")
    if role == "reference" or pack in {"qwen3vl", "whisper"}:
        modules.extend(["torch", "transformers"])
    if pack == "qwen3vl" or (role == "reference" and pack in {"siglip2", "whisper", "florence2"}):
        modules.append("torchvision")
    if role == "reference" and pack in {"siglip2", "qwen3vl", "whisper"}:
        modules.append("onnxscript")
    if pack == "masked_lm":
        modules.append("sentencepiece")
    if pack == "whisper":
        modules.extend(["scipy", "soundfile"])
    return modules


ROLE_PROBE = """
import importlib, importlib.metadata as metadata, importlib.util, sys
pack, role, version, *modules = sys.argv[1:]
distribution = metadata.distribution('inferenced-recipe-' + pack)
assert distribution.version == version and role in distribution.metadata.get_all('Provides-Extra', [])
package = 'inferenced_recipe_' + pack
assert importlib.util.find_spec(package)
for name in (('pipeline',) if role == 'serve' else ('reference', 'export')):
    assert importlib.util.find_spec(package + '.' + name)
for name in modules:
    importlib.import_module(name)
if 'torch' in modules:
    assert metadata.version('torch') == '2.11.0+cpu' and importlib.import_module('torch').version.cuda is None
if role == 'serve':
    assert 'CPUExecutionProvider' in importlib.import_module('onnxruntime').get_available_providers()
"""


def provision(pack, directory, wheel, wheelhouse):
    offline = os.environ.get("PIP_NO_INDEX", "").strip().lower() in {"1", "true", "yes", "on"}
    if SHARED_WHEELS.get(pack, pack) in {"qwen3vl", "whisper", "clap", "ctc_asr"} and any(not os.access("/usr/bin/" + program, os.X_OK) for program in ("ffmpeg", "ffprobe")):
        raise Fault("RECIPE_UNAVAILABLE", "This media recipe requires ffmpeg and ffprobe in /usr/bin")
    for role in ("serve", "reference"):
        runtime = directory / role
        python = runtime / "bin/python"
        run([sys.executable, "-I", "-m", "venv", "--without-pip", "--copies", runtime],
            f"Could not create the {pack} {role} environment. Install Python venv support")
        # pip is a downloader dependency. --python can install into a worker
        # venv even when that worker's base Python omits ensurepip.
        pip = [sys.executable, "-I", "-m", "pip", "--isolated", "--python", str(python)]
        extra = REFERENCE_EXTRAS.get(pack, role) if role == "reference" else role
        requirements = [f"{wheel}[{extra}]"]
        modules = role_modules(pack, role)
        cpu_torch = "torch" in modules
        if cpu_torch:
            requirements.append("torch==2.11.0+cpu")
            if "torchvision" in modules:
                requirements.append("torchvision==0.26.0+cpu")
        locations = ["--no-index"] if offline else ["--index-url", "https://pypi.org/simple"]
        if cpu_torch and not offline:
            locations += ["--extra-index-url", "https://download.pytorch.org/whl/cpu"]
        if wheelhouse:
            locations += ["--find-links", wheelhouse]
        run([*pip, "--disable-pip-version-check", "--no-input", "install", "--only-binary=:all:",
             *locations, *requirements],
            f"Could not install {pack} {role} wheels. Check wheel availability for this Python and platform, disk space and index access")
        run([*pip, "check"], f"The {pack} {role} wheel dependencies are inconsistent")
        run([python, "-I", "-c", ROLE_PROBE, SHARED_WHEELS.get(pack, pack), extra, VERSION, *modules],
            f"The {pack} {role} interpreter could not load the matching recipe and CPU dependencies")


def ensure_recipe(pack, root, wheelhouse=None):
    """Return the ready package directory, publishing only complete worker pairs."""
    if not isinstance(pack, str) or pack not in PACKS:
        raise Fault("NEEDS_ADAPTER", "Unknown recipe package")
    root = Path(root).expanduser().absolute()
    expected = {"schema_version": 1, "pack": pack, "version": VERSION}
    directory = root / pack
    try:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        owned_directory(root)
        descriptor = os.open(root / f".{pack}.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        with os.fdopen(descriptor, "r+b") as lock:
            info = os.fstat(lock.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o022:
                raise Fault("UNAUTHORIZED", "The recipe installation lock must be a private regular file")
            fcntl.flock(lock, fcntl.LOCK_EX)
            if os.path.lexists(directory):
                owned_directory(directory)
                if os.path.lexists(directory / "ready.json"):
                    if marker_matches(directory / "ready.json", expected):
                        validate_layout(directory)
                        return directory
                    raise Fault("RECIPE_CONFLICT", "An incompatible or incomplete ready recipe already exists; choose a new recipe root")
                if not marker_matches(directory / ".installing.json", expected):
                    raise Fault("RECIPE_CONFLICT", "Keeping an existing recipe directory that was not created by this installer")
            else:
                # The ownership marker and empty directory become visible together.
                with tempfile.TemporaryDirectory(dir=root) as raw:
                    seed = Path(raw) / pack
                    seed.mkdir(mode=0o700)
                    marker = os.open(seed / ".installing.json", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                    with os.fdopen(marker, "w") as stream:
                        json.dump(expected, stream)
                        stream.flush()
                        os.fsync(stream.fileno())
                    seed.rename(directory)
            with tempfile.TemporaryDirectory(dir=root) as raw:
                wheel_name = SHARED_WHEELS.get(pack, pack)
                if wheelhouse is None:
                    wheel = github_wheel(wheel_name, Path(raw))
                else:
                    wheelhouse = Path(wheelhouse).expanduser().resolve()
                    wheel = wheelhouse / f"inferenced_recipe_{wheel_name}-{VERSION}-py3-none-any.whl"
                    if not wheel.is_file():
                        raise Fault("RECIPE_UNAVAILABLE", f"The wheelhouse is missing {wheel.name}")
                # A failed pip operation can leave incomplete dist-info. Rebuild
                # only managed partial environments, always at their final paths.
                for role in ("serve", "reference"):
                    partial = directory / role
                    if os.path.lexists(partial):
                        owned_directory(partial)
                        shutil.rmtree(partial)
                provision(pack, directory, wheel, wheelhouse)
                validate_layout(directory)
            # A hard link publishes the complete marker atomically without
            # overwriting another process's file.
            progress = directory / ".installing.json"
            os.link(progress, directory / "ready.json")
            progress.unlink()
            parent = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(parent)
            finally:
                os.close(parent)
            return directory
    except OSError as error:
        raise Fault("RECIPE_UNAVAILABLE", "Could not access the recipe environment. Check directory ownership, permissions and disk space") from error

"""Read and atomically edit an existing user broker or the SDK socket preference."""
import fcntl
import json
import os
from pathlib import Path
import stat
import subprocess
import tempfile

from .config import validate_config
from .protocol import Fault, strict_loads
from .user_config import xdg

USER_UNIT = "inferenced-04.service"


def client_file():
    return xdg("XDG_CONFIG_HOME", Path.home() / ".config") / "system-inference/client.json"


def service_file():
    """Recognize an existing custom user unit without parsing systemd quoting or drop-ins."""
    home = xdg("XDG_CONFIG_HOME", Path.home() / ".config")
    default = home / "inferenced/config.json"
    if not (home / "systemd/user" / USER_UNIT).is_file():
        return default
    try:
        pid = subprocess.check_output(
            ["/usr/bin/systemctl", "--user", "show", "--property=MainPID", "--value", USER_UNIT],
            stderr=subprocess.DEVNULL, text=True, timeout=2).strip()
        if pid.isdecimal() and int(pid):
            process = Path("/proc") / pid
            if process.stat().st_uid == os.getuid():
                args = os.fsdecode((process / "cmdline").read_bytes()).rstrip("\0").split("\0")
                if len(args) >= 3 and Path(args[-3]).name == "inferenced" and args[-2] == "--config":
                    path = Path(args[-1])
                    if path.is_absolute():
                        return path
    except (OSError, subprocess.SubprocessError):
        pass
    return default


def read_document(path, *, optional=False):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        if optional:
            return {}
        raise
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > 262144:
            raise ValueError(f"Expected a regular JSON file up to 256 KiB at {path}")
        try:
            raw = stream.read(info.st_size + 1)
            if len(raw) != info.st_size:
                raise ValueError("Configuration changed while reading.")
            doc = strict_loads(raw.decode("utf-8"))
        except (ValueError, RecursionError) as error:
            raise ValueError(f"Invalid JSON in {path}") from error
        if not isinstance(doc, dict):
            raise ValueError(f"Expected a JSON object at {path}")
        return doc


def broker_file(service):
    options = read_document(service)
    broker = options.get("broker_config")
    if options.get("version") != 2 or not isinstance(broker, str) or not Path(broker).is_absolute():
        raise ValueError(f"Expected a version 2 service configuration with an absolute broker_config at {service}")
    _check_owner(service, service.lstat())
    operators = options.get("operators")
    if not isinstance(operators, list) or not all(type(uid) is int for uid in operators):
        raise ValueError("Invalid service operators.")
    if os.getuid() not in operators:
        raise Fault("UNAUTHORIZED", "Only a configured operator may edit this user service.")
    return Path(broker)


def validate_broker(path, doc):
    if doc.get("production") is not False:
        raise Fault("UNAUTHORIZED", "Only per-user brokers can be configured here. Contact the system operator.")
    try:
        return validate_config(doc, path)
    except (TypeError, RecursionError) as error:
        raise ValueError(f"Invalid broker configuration at {path}") from error


def _check_owner(path, info):
    if info.st_uid != os.getuid() or info.st_mode & 0o022:
        raise Fault("UNAUTHORIZED", f"Expected your own configuration without group or other write access at {path}")


def edit(path, change, *, client=False):
    """Lock the directory as inferenced-init does, and preserve unrelated explicit keys."""
    if client:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        _check_owner(path.parent, os.fstat(directory))
        fcntl.flock(directory, fcntl.LOCK_EX)
        info = None
        if not client or path.exists() or path.is_symlink():
            info = path.lstat()
            _check_owner(path, info)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError(f"Refusing to replace a link or special file at {path}")
        doc = read_document(path, optional=client)
        result = change(doc)
        if not result["changed"]:
            return result
        data = (json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
        if len(data) > 262144:
            raise ValueError("Updated configuration would exceed 256 KiB.")
        with tempfile.TemporaryDirectory(dir=path.parent) as staging:
            staged = Path(staging) / path.name
            with staged.open("xb") as stream:
                os.fchmod(stream.fileno(), 0o600)
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                current = path.lstat()
            except FileNotFoundError:
                current = None
            if (current is None) != (info is None) or (info is not None and
                    (current.st_ino, current.st_ctime_ns) != (info.st_ino, info.st_ctime_ns)):
                raise ValueError(f"Configuration changed while editing {path}. Retry the command.")
            os.replace(staged, path)
            os.fsync(directory)
        return result
    finally:
        os.close(directory)

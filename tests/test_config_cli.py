"""Per-user broker limits and client settings work offline."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from inference_client import locate

from system_inference import config, settings
from system_inference.appliance.v4 import cli


@pytest.fixture
def user(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.delenv("INFERENCE_SOCKET", raising=False)
    monkeypatch.setattr(cli, "API", lambda *a, **kw: pytest.fail("Unexpected daemon call"))
    service = tmp_path / "inferenced/config.json"
    service.parent.mkdir(mode=0o700)
    broker = service.with_name("broker.json")
    broker.write_text(json.dumps({
        "version": 1, "production": False, "socket_path": "/run/example/inference.sock",
        "registry_path": "/tmp/registry", "state_dir": "/tmp/state", "runtime_python": "/usr/bin/python3",
        "runtime_roots": [str(tmp_path)], "limits": {"memory_bytes": config.DEFAULTS["memory_bytes"]},
        "identities": {str(os.getuid()): {"profiles": ["private"], "purposes": ["run"], "classes": ["interactive"]}},
    }))
    service.write_text(json.dumps({"version": 2, "state_dir": "/tmp/store", "operators": [os.getuid()],
                                   "broker_config": str(broker)}))
    broker.chmod(0o600)
    service.chmod(0o600)
    return broker


def invoke(capsys, *args):
    assert cli.main(["config", *args, "--json"]) == 0
    return json.loads(capsys.readouterr().out)


def test_grouped_settings_and_help(user, capsys):
    with pytest.raises(SystemExit) as done:
        cli.main(["config", "--help"])
    assert done.value.code == 0
    help_text = capsys.readouterr().out
    for key in (*config.DEFAULTS, "device_budget", "client_socket"):
        assert key.replace("_", "-") in help_text
    assert cli.main(["config", "--format", "plain"]) == 0
    listing = capsys.readouterr().out
    assert all(t in listing for t in ("max-sessions", "32.00 GiB", "client-socket", "Connections and jobs"))
    assert "private" not in listing
    assert set(invoke(capsys, "list")["limits"]) == {k.replace("_", "-") for k in config.DEFAULTS}


def test_preview_edit_reset_and_noop(user, capsys):
    before = user.read_bytes()
    result = invoke(capsys, "set", "max-sessions", "5", "--dry-run")
    assert result["previous"] == 2 and result["value"] == 5 and result["dry_run"]
    assert user.read_bytes() == before
    assert cli.main(["config", "--format", "plain", "set", "max-sessions", "5"]) == 0
    assert "systemctl --user restart inferenced-04.service" in capsys.readouterr().out
    assert user.stat().st_mode & 0o777 == 0o600
    assert json.loads(user.read_text())["limits"] == {"memory_bytes": config.DEFAULTS["memory_bytes"], "max_sessions": 5}
    assert config.load_config(user)["limits"]["max_sessions"] == 5
    inode = user.stat().st_ino
    assert not invoke(capsys, "set", "max-sessions", "5")["changed"]
    assert user.stat().st_ino == inode
    assert invoke(capsys, "get", "max-sessions")["explicit"]
    assert invoke(capsys, "reset", "max-sessions")["value"] == config.DEFAULTS["max_sessions"]
    assert json.loads(user.read_text()) == json.loads(before)


@pytest.mark.parametrize("key,text,value", [
    ("queue-bytes", "16M", 16 * 1024**2), ("device-memory-reserve", "512m", 512 * 1024**2),
    ("background-cpu-pressure", "0", 0), ("queue-total", "128", 128),
    ("connections-per-uid", "8", 8), ("idle-seconds", "900", 900), ("memory-bytes", "8G", 8 * 1024**3),
])
def test_reload_uses_saved_value(user, key, text, value, capsys):
    assert invoke(capsys, "set", key, text)["restart_required"]
    assert config.load_config(user)["limits"][key.replace("-", "_")] == value
    invoke(capsys, "reset", key)
    assert key.replace("-", "_") not in json.loads(user.read_text())["limits"]
    assert config.load_config(user)["limits"] == config.DEFAULTS


@pytest.mark.parametrize("args", [
    ["set", "threads", "8"], ["set", "max-sessions", "17"], ["set", "idle-seconds", "-1"],
    ["set", "queue-bytes", "65M"], ["set", "background-cpu-pressure", "101"],
    ["set", "socket-path", "/tmp/new"], ["set", "identities", "{}"], ["set", "memory-bytes", "20%"],
    ["set", "device-budget", "1G"], ["set", "device-budget", "16M", "--device", "accelerator-1"],
    ["set", "device-budget", "1G", "--device", "x\nnext"], ["set", "max-sessions", "4", "--socket", "/elsewhere"],
    ["set", "client-socket", "relative.sock"], ["set", "memory-limit", "101%"],
])
def test_invalid_edits_leave_files_untouched(user, args, capsys):
    before = user.read_bytes()
    assert cli.main(["config", *args]) == 2
    assert json.loads(capsys.readouterr().err)["error"]["message"]
    assert user.read_bytes() == before
    assert not settings.client_file().exists()


def test_accelerator_budget(user, monkeypatch, capsys):
    monkeypatch.setattr("system_inference.hardware.discover", lambda: [
        SimpleNamespace(id="accelerator-1", model="Demo", kind="gpu", accessible=True)])
    assert invoke(capsys, "get", "device-budget")["devices"] == {"accelerator-1": "Demo"}
    invoke(capsys, "set", "device-budget", "6G", "--device", "accelerator-1")
    assert config.load_config(user)["device_budgets"] == {"accelerator-1": 6 * 1024**3}
    invoke(capsys, "reset", "device-budget", "--device", "accelerator-1")
    assert not config.load_config(user)["device_budgets"]


def test_sdk_preference_works_without_daemon(user, capsys, monkeypatch):
    user.with_name("config.json").unlink()
    target = settings.client_file()
    path = "/run/example/inference.sock"
    invoke(capsys, "set", "client-socket", path, "--dry-run")
    assert not target.parent.exists()
    assert not invoke(capsys, "set", "client-socket", path)["restart_required"]
    assert locate() == path and locate(control=True) == "/run/example/control.sock"
    assert target.stat().st_mode & 0o777 == 0o600
    target.write_text(json.dumps({"socket": path, "future": True}))
    monkeypatch.setenv("INFERENCE_SOCKET", "/override.sock")
    assert invoke(capsys, "get", "client-socket")["environment"] == locate()
    invoke(capsys, "reset", "client-socket")
    assert json.loads(target.read_text()) == {"future": True}


def test_custom_unit_and_explicit_file(user, capsys, monkeypatch):
    other = user.with_name("custom config.json")
    user.with_name("config.json").rename(other)
    unit = user.parents[1] / "systemd/user" / settings.USER_UNIT
    unit.parent.mkdir(parents=True)
    unit.touch()
    monkeypatch.setattr(settings.subprocess, "check_output", lambda *a, **kw: str(os.getpid()))
    with monkeypatch.context() as m:
        m.setattr(Path, "read_bytes", lambda _: b"python\0/bin/inferenced\0--config\0" + os.fsencode(other) + b"\0")
        assert settings.service_file() == other
    assert invoke(capsys, "--config", str(other), "get", "idle-seconds")["file"] == str(user)
    invoke(capsys, "set", "idle-seconds", "120", "--config", str(other))
    assert config.load_config(user)["limits"]["idle_seconds"] == 120


def test_only_user_brokers_owned_by_operator(user, capsys):
    doc = json.loads(user.read_text())
    user.write_text(json.dumps({**doc, "production": True}))
    assert cli.main(["config", "set", "idle-seconds", "120"]) == 5
    assert json.loads(user.read_text())["production"]
    service = user.with_name("config.json")
    options = json.loads(service.read_text())
    service.write_text(json.dumps({**options, "operators": []}))
    user.write_text(json.dumps(doc))
    assert cli.main(["config", "set", "idle-seconds", "120"]) == 5
    assert json.loads(user.read_text()) == doc


def test_preserve_invalid_files_and_links(user, capsys):
    before = user.read_bytes()
    other = user.with_name("untouched")
    user.rename(other)
    user.symlink_to(other)
    assert cli.main(["config", "set", "idle-seconds", "60"]) != 0
    assert user.is_symlink() and other.read_bytes() == before
    user.unlink()
    user.write_text('{"duplicate":0, "duplicate":1}')
    user.chmod(0o600)
    assert cli.main(["config", "set", "idle-seconds", "60"]) != 0
    assert user.read_text() == '{"duplicate":0, "duplicate":1}'


def test_interrupted_replace(user, monkeypatch):
    before = user.read_bytes()
    def fail(*args):
        raise OSError("write interrupted")
    monkeypatch.setattr(settings.os, "replace", fail)
    assert cli.main(["config", "set", "idle-seconds", "60"]) != 0
    assert user.read_bytes() == before
    assert set(user.parent.iterdir()) == {user, user.with_name("config.json")}


def test_settings_after_user_init(tmp_path, monkeypatch, capsys):
    from system_inference.user_config import initialize
    for variable, subdir in (("XDG_CONFIG_HOME", "config"), ("XDG_DATA_HOME", "data"),
                             ("XDG_STATE_HOME", "state"), ("XDG_RUNTIME_DIR", "run")):
        monkeypatch.setenv(variable, str(tmp_path / subdir))
    monkeypatch.setattr("sys.prefix", str(tmp_path))
    service = initialize()
    broker = service.with_name("broker.json")
    assert invoke(capsys, "get", "memory-bytes")["value"] == config.DEFAULTS["memory_bytes"]
    assert invoke(capsys, "set", "memory-bytes", "12G")["restart_required"]
    assert config.load_config(broker)["limits"]["memory_bytes"] == 12 * 1024**3
    assert invoke(capsys, "reset", "memory-bytes")["value"] == 32 * 1024**3


def test_group_writable_broker_is_preserved(user):
    user.chmod(0o660)
    before = user.read_bytes()
    assert cli.main(["config", "set", "max-sessions", "4"]) == 5
    assert user.read_bytes() == before


def test_interleaved_external_edit_preserved(user, monkeypatch):
    original = settings.os.fsync
    newer = json.loads(user.read_text())
    newer["limits"]["idle_seconds"] = 345

    def external_write(fd):
        user.write_text(json.dumps(newer))
        original(fd)

    monkeypatch.setattr(settings.os, "fsync", external_write)
    assert cli.main(["config", "set", "max-sessions", "8"]) == 2
    assert json.loads(user.read_text()) == newer

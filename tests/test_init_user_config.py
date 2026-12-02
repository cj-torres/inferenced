"""An empty initial catalogue is usable without granting access to legacy models."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest

from system_inference.config import load_config
from system_inference.protocol import Fault
from system_inference.registry import Registry
from system_inference.server import Supervisor


@pytest.fixture
def initialize(tmp_path, monkeypatch):
    for variable, subdir in (("XDG_CONFIG_HOME", "config"), ("XDG_DATA_HOME", "data"),
                             ("XDG_STATE_HOME", "state"), ("XDG_RUNTIME_DIR", "run")):
        monkeypatch.setenv(variable, str(tmp_path / subdir))
    monkeypatch.setattr("sys.prefix", str(tmp_path))
    return runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/init_user_config.py"))["initialize"]


def test_empty_registry_and_exact_caller_policy(initialize):
    config = initialize()
    config_time = config.stat().st_mtime_ns
    assert initialize() == config
    assert config.stat().st_mtime_ns == config_time
    service = json.loads(config.read_text())
    broker = load_config(service["broker_config"])
    assert broker["limits"]["memory_bytes"] == 32 * 1024**3
    assert service["operators"] == [os.getuid()]
    assert Registry(broker["registry_path"]).profiles == {}
    stub = SimpleNamespace(config=broker, refresh_registry=lambda: None)
    assert Supervisor.authorized(stub, os.getuid())["profiles"] == []
    with pytest.raises(Fault, match="denies"):
        Supervisor.authorized(stub, os.getuid(), profile="sha256:" + "0" * 64)


def test_keep_customized_config_on_rerun(initialize):
    config = initialize()
    broker_path = config.parent / "broker.json"
    original = json.loads(broker_path.read_text())
    original["limits"]["memory_bytes"] = 4 * 1024**3
    broker_path.write_text(json.dumps(original))
    with pytest.raises(ValueError, match="Keeping existing configuration"):
        initialize()
    assert json.loads(broker_path.read_text()) == original


def test_resume_interrupted_setup(initialize):
    config = initialize()
    registry = config.parent / "registry.json"
    registry_time = registry.stat().st_mtime_ns
    config.unlink()
    assert initialize().exists()
    assert registry.stat().st_mtime_ns == registry_time


def test_concurrent_first_run_publishes_one_complete_configuration(initialize):
    with ThreadPoolExecutor(max_workers=4) as threads:
        files = list(threads.map(lambda _: initialize(), range(4)))
    assert len(set(files)) == 1
    assert set(file.name for file in files[0].parent.iterdir()) == {"broker.json", "registry.json", "config.json"}


def test_external_registry_is_not_an_automatic_grant(initialize, tmp_path):
    example_dir = tmp_path / "example"
    example_dir.mkdir(mode=0o700)
    registry = example_dir / "registry.json"
    registry.write_text('{"version":2,"revision":1,"profiles":[],"executions":[]}')
    with pytest.raises(ValueError, match="single affine-demo profile"):
        initialize(registry)
    assert not (tmp_path / "config" / "inferenced" / "config.json").exists()

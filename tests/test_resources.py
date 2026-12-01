import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

from system_inference.resources import ResourceError, WorkerResources

ROOT = Path(__file__).resolve().parents[1]


def unavailable():
    raise ResourceError("test delegation unavailable")


def test_production_refuses_missing_delegation(tmp_path, monkeypatch):
    manager = WorkerResources(True, tmp_path, 256 * 1024**2)
    monkeypatch.setattr(manager, "_self_group", unavailable)
    with pytest.raises(ResourceError, match="Production requires"):
        manager.prepare()
    assert manager.contained is False


def test_development_fallback_is_explicit_and_budgeted(tmp_path, monkeypatch):
    manager = WorkerResources(False, tmp_path, 128 * 1024**2)
    monkeypatch.setattr(manager, "_self_group", unavailable)
    assert manager.prepare()["contained"] is False
    first = manager.reserve("profile-one", 80 * 1024**2)
    assert manager.usage(first)["contained"] is False
    assert manager.kill(first)["reclaimed"] is False
    with pytest.raises(ResourceError, match="exceed"):
        manager.reserve("profile-two", 80 * 1024**2)
    assert manager.remove(first)["removed"]
    with pytest.raises(ResourceError, match="Unknown"):
        manager.usage(first)


def test_attachment_refuses_supervisor_and_unowned_process(tmp_path, monkeypatch):
    manager = WorkerResources(False, tmp_path, 128 * 1024**2)
    monkeypatch.setattr(manager, "_self_group", unavailable)
    handle = manager.reserve("test", 32 * 1024**2)
    with pytest.raises(ResourceError):
        manager.attach(handle, os.getpid())
    with pytest.raises(ResourceError):
        manager.attach(handle, os.getppid())
    manager.remove(handle)


@pytest.mark.parametrize("memory,pids", [(0,64),(16*1024**2,0),(129*1024**2,64),(True,64),(32*1024**2,True)])
def test_invalid_limits_denied(tmp_path, monkeypatch, memory, pids):
    manager = WorkerResources(False, tmp_path, 128*1024**2)
    monkeypatch.setattr(manager, "_self_group", unavailable)
    with pytest.raises(ResourceError):
        manager.reserve("test", memory, pids)


def test_real_delegated_cgroup_isolates_memory_and_kills_only_worker(tmp_path):
    if os.environ.get("INFERENCED_TEST_SYSTEMD") != "1":
        pytest.skip("Set INFERENCED_TEST_SYSTEMD=1 to test a delegated user unit")
    if not shutil.which("systemd-run"):
        pytest.skip("systemd-run unavailable")
    unit = "system-inference-resource-test-" + uuid.uuid4().hex[:10]
    script = f"""
import sys,subprocess,time,json,os
sys.path.insert(0,{str(ROOT)!r})
from system_inference.resources import WorkerResources
r=WorkerResources(True,{str(tmp_path)!r},256*1024**2)
assert r.prepare()['contained']
h=r.reserve('worker',48*1024**2,pids=16)
p=subprocess.Popen([sys.executable,'-I','-c','import sys,time;sys.stdin.buffer.read(1);a=bytearray(96*1024**2);time.sleep(30)'],stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
r.attach(h,p.pid)
p.stdin.write(b'x');p.stdin.flush()
p.wait(timeout=15)
assert p.returncode < 0
u=r.usage(h)
assert u['memory_events']['oom_kill']>=1, u
assert u['memory_peak_bytes'] >= 40*1024**2, u
r.remove(h)
h=r.reserve('worker2',32*1024**2,pids=16)
p=subprocess.Popen([sys.executable,'-I','-c','import sys,time;sys.stdin.buffer.read(1);time.sleep(30)'],stdin=subprocess.PIPE)
r.attach(h,p.pid)
p.stdin.write(b'x');p.stdin.flush()
k=r.kill(h)
assert k['contained'] and k['kill_requested']
p.wait(timeout=5)
assert not r.usage(h)['populated']
r.remove(h)
print(json.dumps({{'contained':True,'worker_oom_kill':True,'supervisor_survived':True,'cgroup_kill':True,'memory_peak_bytes':u['memory_peak_bytes']}}))
"""
    proc = subprocess.run(["systemd-run", "--user", "--quiet", "--wait", "--pipe", "--collect", "--unit", unit, "-p", "Delegate=memory pids", "-p", "MemoryMax=256M", "-p", "TasksMax=128", sys.executable, "-I", "-c", script], capture_output=True, timeout=40)
    if proc.returncode and any(marker in proc.stderr for marker in (b"Failed to connect to bus", b"Access denied", b"delegated", b"Production requires", b"not supported")):
        pytest.skip("User systemd manager does not offer memory/pids delegation: " + proc.stderr.decode()[-300:])
    assert proc.returncode == 0, proc.stdout.decode() + proc.stderr.decode()
    result = json.loads(proc.stdout)
    assert result["contained"] and result["worker_oom_kill"] and result["supervisor_survived"] and result["cgroup_kill"]

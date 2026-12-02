import asyncio
from types import SimpleNamespace as State

import pytest

from system_inference import capacity
from system_inference.config import DEFAULTS
from system_inference.hardware import Device
from system_inference.protocol import Fault

G = capacity.GiB


def broker(monkeypatch):
    monkeypatch.setattr(capacity, "system_memory", lambda: (48 * G, 40 * G))
    gpu = Device("card", "gpu", "cuda", "GPU", "driver", memory_total=24 * G, memory_free=23 * G)
    return State(resources=State(handles={}, parent_memory_max_bytes=32 * G), sessions={}, native_sessions={},
                 config={"limits": dict(DEFAULTS, max_sessions=4), "device_budgets": {"card": 22 * G}},
                 devices=[gpu], lock=asyncio.Lock(), is_pinned=lambda w: w.pinned)


def worker(pool, key, ram, device="cpu", vram=0):
    entry = {"execution": {"execution_id": key, "device": {"id": device}}, "load_memory_bytes": ram,
             "device_memory_bytes": vram}
    w = State(state="READY", entry=entry, last_used=0, running=None, queues={}, lease_count=0, pinned=False,
              reclamation_pending=False, device_reclamation_pending=False, resource=State(removed=False, memory_bytes=ram))

    async def kill(graceful):
        assert graceful
        w.state = "UNLOADED"
        w.resource.removed = True

    w.kill = kill
    pool[key] = w
    return w


def test_hard_ram_limit_includes_headroom_and_reports_lower_cgroup(monkeypatch):
    b = broker(monkeypatch)
    assert DEFAULTS["memory_bytes"] == 32 * G
    b.resources.parent_memory_max_bytes = 20 * G
    load = capacity.Load("id", 20 * G, "cpu", 0)
    row = capacity.estimate(b, load, [], (48 * G, 40 * G))
    assert row["state"] == "exceeds_limits" and "21.00 GiB" in row["message"]
    with pytest.raises(Fault, match="MemoryMax") as failure:
        asyncio.run(capacity.make_room(b, load))
    assert not failure.value.retryable


def test_shared_ram_admission_frees_only_idle_model(monkeypatch):
    b = broker(monkeypatch)
    idle = worker(b.native_sessions, "generator", 18 * G)
    busy = worker(b.sessions, "active", 8 * G)
    busy.lease_count = 1
    b.resources.handles = {k: w.resource for k, w in {**b.sessions, **b.native_sessions}.items()}
    asyncio.run(capacity.make_room(b, capacity.Load("new", 8 * G, "cpu", 0)))
    assert idle.state == "UNLOADED" and busy.state == "READY"


@pytest.mark.parametrize("protected", ["lease_count", "running", "queues", "pinned", "loading"])
def test_pressure_protects_referenced_models(monkeypatch, protected):
    b = broker(monkeypatch)
    monkeypatch.setattr(capacity, "system_memory", lambda: (48 * G, G))
    w = worker(b.sessions, "model", 8 * G)
    if protected == "loading":
        w.state = "LOADING"
    else:
        setattr(w, protected, {"interactive": [1]} if protected == "queues" else True)
    asyncio.run(capacity.relieve_pressure(b))
    assert w.state in ("READY", "LOADING")


def test_gpu_budget_reclaims_only_same_device(monkeypatch):
    b = broker(monkeypatch)
    other = worker(b.sessions, "cpu", G)
    gpu = worker(b.native_sessions, "image", 2 * G, "card", 16 * G)
    monkeypatch.setattr(capacity, "discover", lambda: b.devices)
    asyncio.run(capacity.make_room(b, capacity.Load("new", G, "card", 8 * G)))
    assert gpu.state == "UNLOADED" and other.state == "READY"


def test_periodic_gpu_pressure_releases_only_oldest_idle_gpu_model(monkeypatch):
    from dataclasses import replace
    b = broker(monkeypatch)
    b.devices = [replace(b.devices[0], memory_free=100 * capacity.MiB)]
    cpu = worker(b.sessions, "cpu", G)
    first = worker(b.native_sessions, "first", G, "card", G)
    second = worker(b.native_sessions, "second", G, "card", G)
    second.last_used = 1
    asyncio.run(capacity.relieve_pressure(b))
    assert [first.state, second.state, cpu.state] == ["UNLOADED", "READY", "READY"]

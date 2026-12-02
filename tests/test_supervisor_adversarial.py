"""Deterministic boundary tests for cancellation, admission and worker receipts.

The supervisor/connection/scheduler under test are production classes. Only model
loading and OS socket writes are replaced where they are irrelevant to the race.
Actual inference and OS isolation are exercised in the live suites separately.
"""
import asyncio
import collections
import copy
import logging
import time
from types import SimpleNamespace

import pytest

import system_inference.server as server_module
from system_inference.config import DEFAULTS
from system_inference.protocol import Fault, encode, strict_loads
from system_inference.server import Connection, Job, Lease, Supervisor, Worker

PROFILE = "sha256:" + "a"*64
SECOND_PROFILE = "sha256:" + "b"*64
READY = {"profile_id": PROFILE, "bundle_id": "bundle", "execution_id": "execution", "dimension": 2,
         "dtype": "float32", "normalization": "l2"}


class Registry:
    revision = 1
    def __init__(self):
        self.profiles = {profile: {"profile_id": profile, "bundle_id": "bundle", "state": "APPROVED",
                                  "certificate": {"execution_id": "execution"}, "execution":{"provider":"CPUExecutionProvider","device":{"type":"cpu"}}, "contract":{"task":"text_embedding"},
                                  "load_memory_bytes": 512*1024*1024, "resident_memory_bytes": 256*1024*1024}
                         for profile in (PROFILE, SECOND_PROFILE)}
    def candidates(self,profile):return [self.get(profile)]
    def execution(self,profile,eid):return self.get(profile)
    def get(self, profile):
        return self.profiles[profile]


def supervisor():
    value = Supervisor.__new__(Supervisor)
    value.config = {"limits": dict(DEFAULTS), "warm_profiles": []}
    value.resources = SimpleNamespace(memory_ceiling=value.config['limits']['memory_bytes'], handles={})
    value.registry = Registry()
    value.sessions, value.loading, value.connections = {}, {}, set()
    value.devices = []
    value.lock = asyncio.Lock()
    value.request_counts, value.queued_by_uid = collections.Counter(), collections.Counter()
    value.queue_count = value.queue_bytes = 0
    value.background_paused = False
    value.instance = "test-supervisor"
    value.log = logging.getLogger("test-supervisor-adversarial")
    value.metrics = {}
    value.authorized = lambda *args, **kwargs: value.registry.get(args[1]) if len(args)>1 else {"profiles": [PROFILE, SECOND_PROFILE]}
    return value


class MemoryWriter:
    """Captures wire replies while retaining normal asynchronous drain scheduling."""
    def __init__(self):
        self.frames = []
        self.closed = False
    def write(self, raw):
        self.frames.append(strict_loads(raw[4:]))
    async def drain(self):
        await asyncio.sleep(0)
    def close(self):
        self.closed = True
    def is_closing(self):
        return self.closed
    async def wait_closed(self):
        pass


def req(rid, method="hello", params=None):
    return {"version": 1, "request_id": rid, "method": method, "params": params or {}, "timeout_ms": 1000}


async def eventually(condition):
    for _ in range(100):
        if condition():
            return
        await asyncio.sleep(.002)
    raise AssertionError("Bounded condition did not become true")


def test_cancel_before_handler_starts_does_not_exhaust_identity_budget():
    async def check():
        s = supervisor()
        called = []
        async def dispatch(conn, request, deadline):
            called.append(request["request_id"])
            return {"version": 1}
        s.dispatch = dispatch
        reader, writer = asyncio.StreamReader(), MemoryWriter()
        conn = Connection(s, reader, writer, 42)
        s.connections.add(conn)
        # Both frames are buffered together: cancellation happens before the
        # event loop starts the target handler coroutine.
        for n in range(20):
            reader.feed_data(encode(req(f"victim-{n}")) + encode(req(f"cancel-{n}", "cancel", {"request_id": f"victim-{n}"})))
        running = asyncio.create_task(conn.run())
        await eventually(lambda: len(writer.frames) >= 20 and not conn.tasks)
        assert s.request_counts[42] == 0
        assert not called, "Every target was cancelled before handler entry"
        reader.feed_data(encode(req("after-cancellations")))
        await eventually(lambda: "after-cancellations" in called and not conn.tasks)
        assert s.request_counts[42] == 0
        assert next(r for r in writer.frames if r["request_id"] == "after-cancellations")["ok"]
        reader.feed_eof()
        await asyncio.wait_for(running, 1)
        assert not s.connections and not conn.tasks and s.request_counts[42] == 0
    asyncio.run(check())


def test_cancelled_background_work_releases_capacity_while_paused():
    async def check():
        s = supervisor()
        s.background_paused = True
        w = Worker(s, PROFILE)
        w.state, w.ready = "READY", dict(READY)
        conn = SimpleNamespace(uid=42, leases={})
        conn.leases["token"] = Lease("token", conn, w, "background", time.monotonic()+300)
        w.lease_count = 1
        for _ in range(8):
            pending = asyncio.create_task(s.embed(conn, {"lease": "token", "profile_id": PROFILE,
                                                         "purpose": "document", "texts": ["a"*65536]}, time.monotonic()+30))
            await eventually(lambda: s.queue_count == 1)
            assert s.queue_bytes == 65536 and s.queued_by_uid[42] == 1
            assert w.choose() is None  # pressure pause must not inhibit cancellation
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            assert s.queue_count == s.queue_bytes == s.queued_by_uid[42] == 0
            assert not w.queues["background"]
        assert w.state == "READY" and w.lease_count == 1
    asyncio.run(check())


def test_simultaneous_acquire_shares_load_and_cancelled_waiter_does_not_abort_it(monkeypatch):
    async def check():
        s = supervisor()
        starts, released = [], asyncio.Event()
        class ControlledWorker(Worker):
            async def start(self):
                starts.append(self.profile)
                await released.wait()
                self.state, self.ready = "READY", dict(READY)
                return self
        monkeypatch.setattr(server_module, "Worker", ControlledWorker)
        first = asyncio.create_task(s.get_worker(PROFILE))
        await eventually(lambda: len(starts) == 1)
        second = asyncio.create_task(s.get_worker(PROFILE))
        await asyncio.sleep(0)
        assert not second.done(), "Second caller must wait for shared load"
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert not second.done() and len(starts) == 1
        released.set()
        loaded = await asyncio.wait_for(second, 1)
        assert loaded is s.sessions[PROFILE]
        assert await s.get_worker(PROFILE) is loaded
        assert len(starts) == 1
    asyncio.run(check())


def test_concurrent_acquisition_cannot_exceed_per_connection_lease_cap():
    async def check():
        s = supervisor()
        w = Worker(s, PROFILE)
        w.state, w.ready = "READY", dict(READY)
        conn = SimpleNamespace(uid=42, leases={})
        gate = asyncio.Event()
        waiting = 0
        async def get_worker(profile,*args):
            nonlocal waiting
            waiting += 1
            await gate.wait()
            return w
        s.get_worker = get_worker
        for i in range(7):
            token = f"old-{i}"
            conn.leases[token] = Lease(token, conn, w, "interactive", time.monotonic()+300)
        w.entry=s.registry.get(PROFILE);w.selection={"placement":"cpu"}
        w.lease_count = 7
        calls = [asyncio.create_task(s.dispatch(conn, req(f"acquire-{i}", "acquire", {"profile_id": PROFILE}), time.monotonic()+30)) for i in range(8)]
        await eventually(lambda: waiting == 8)
        gate.set()
        outcomes = await asyncio.gather(*calls, return_exceptions=True)
        assert sum(isinstance(v, dict) for v in outcomes) == 1
        assert all(isinstance(v, dict) or isinstance(v, Fault) and v.code == "RESOURCE_EXHAUSTED" for v in outcomes)
        assert len(conn.leases) == w.lease_count == 8
    asyncio.run(check())


def test_loading_reservation_cannot_be_spent_by_a_second_profile(monkeypatch):
    async def check():
        s = supervisor()
        s.config["limits"]["memory_bytes"] = 800*1024*1024
        started, gate = asyncio.Event(), asyncio.Event()
        class ControlledWorker(Worker):
            async def start(self):
                started.set()
                await gate.wait()
                self.state, self.ready = "READY", dict(READY)
                return self
        monkeypatch.setattr(server_module, "Worker", ControlledWorker)
        first = asyncio.create_task(s.get_worker(PROFILE))
        await asyncio.wait_for(started.wait(), 1)
        with pytest.raises(Fault) as denied:
            await s.get_worker(SECOND_PROFILE)
        assert denied.value.code == "RESOURCE_EXHAUSTED"
        assert SECOND_PROFILE not in s.sessions
        gate.set()
        await first
    asyncio.run(check())


def test_scheduler_bounds_background_delay_and_rotates_identities():
    s = supervisor()
    w = Worker(s, PROFILE)
    for cls in ("interactive", "background"):
        for uid in (1, 1, 1, 2, 2, 2, 3, 3, 3):
            w.queues[cls].append(SimpleNamespace(uid=uid, service_class=cls))
    selected = [w.choose() for _ in range(10)]
    assert [j.service_class for j in selected[:5]] == ["interactive"]*4+["background"]
    assert [j.service_class for j in selected[5:]] == ["interactive"]*4+["background"]
    assert [j.uid for j in selected[:4]] == [1, 2, 3, 1]
    s.background_paused = True
    w.queues["interactive"].clear()
    assert w.choose() is None
    s.background_paused = False
    assert w.choose().service_class == "background"


def test_reconnected_same_uid_cannot_reuse_lease_and_expiry_releases_reservation():
    s = supervisor()
    w = Worker(s, PROFILE)
    w.state, w.ready = "READY", dict(READY)
    first = SimpleNamespace(uid=42, leases={})
    reconnected = SimpleNamespace(uid=42, leases={})
    first.leases["opaque"] = Lease("opaque", first, w, "interactive", time.monotonic()+300)
    w.lease_count = 1
    with pytest.raises(Fault) as stolen:
        s.lease(reconnected, "opaque", PROFILE)
    assert stolen.value.code == "LEASE_EXPIRED"
    with pytest.raises(Fault) as wrong_profile:
        s.lease(first, "opaque", SECOND_PROFILE)
    assert wrong_profile.value.code == "PROFILE_MISMATCH"
    first.leases["opaque"].expiry = time.monotonic()-1
    with pytest.raises(Fault) as expired:
        s.lease(first, "opaque", PROFILE)
    assert expired.value.code == "LEASE_EXPIRED"
    assert not first.leases and w.lease_count == 0
    s.release(first, "opaque")
    assert w.lease_count == 0


@pytest.mark.parametrize("mutation", [
    {"profile_id": SECOND_PROFILE}, {"bundle_id": "other"}, {"execution_id": "other"},
    {"purpose": "document"}, {"vectors": []}, {"vectors": [[1.0]]}, {"vectors": [[True, 0.0]]},
    {"vectors": [[float("nan"), 0.0]]}, {"vectors": [[float("inf"), 0.0]]},
    {"vectors": [[1e39, 0.0]]}, {"vectors": [[0.0, 0.0]]}, {"token_counts": []},
    {"token_counts": [-1]}, {"truncated_tokens": [1.0]},
])
def test_worker_receipt_substitution_never_reaches_scheduler_result(mutation):
    w = Worker(supervisor(), PROFILE)
    w.ready = dict(READY)
    data = READY | {"purpose": "query", "vectors": [[1.0, 0.0]], "token_counts": [3], "truncated_tokens": [0]}
    with pytest.raises(Fault) as exc:
        w.validate_result(data | mutation, {"purpose": "query", "texts": ["private text"]})
    assert exc.value.code in {"PROFILE_MISMATCH", "WORKER_FAILED"}
    assert "private text" not in str(exc.value)


def test_failed_worker_retains_tracking_until_resources_are_reclaimed(monkeypatch):
    async def check():
        s = supervisor()
        old = Worker(s, PROFILE)
        old.state = "FAILED"
        old.last_used = time.monotonic()-100
        old.reclamation_pending = True
        s.sessions[PROFILE] = old
        class NeverLoad(Worker):
            async def start(self):
                raise AssertionError("A new worker must not replace unreclaimed resources")
        monkeypatch.setattr(server_module, "Worker", NeverLoad)
        with pytest.raises(Fault) as denied:
            await s.get_worker(PROFILE)
        assert denied.value.code in {"RESOURCE_EXHAUSTED", "BACKEND_UNAVAILABLE"}
        assert s.sessions[PROFILE] is old and not s.loading
    asyncio.run(check())


@pytest.mark.parametrize(('provider', 'device', 'pending'), [
    ('CUDAExecutionProvider', 'gpu', True),
    ('CPUExecutionProvider', 'cpu', False),
])
def test_unloading_a_gpu_worker_tracks_its_processes_until_reclaimed(monkeypatch, provider, device, pending):
    from types import SimpleNamespace
    worker = Worker(supervisor(), PROFILE)
    worker.state = 'READY'
    worker.entry = {'execution': {'provider': provider, 'device': {'type': device}}}
    worker.proc = SimpleNamespace(pid=1234, returncode=0)
    monkeypatch.setattr(server_module, 'descendant_pids', lambda pid: {pid, 5678})
    asyncio.run(worker.kill(graceful=True))
    assert worker.state == 'UNLOADED'
    assert worker.device_reclamation_pending is pending
    assert worker.device_pids == ({1234, 5678} if pending else set())


@pytest.mark.parametrize('protected', ['pinned', 'leased', 'running', 'loading', 'reclaiming'])
def test_native_session_limit_evicts_only_idle_workers(monkeypatch, protected):
    from system_inference.appliance import native

    async def exercise():
        broker = supervisor()
        pool = object.__new__(native.NativePool)
        pool.api = SimpleNamespace(broker=broker)
        pool.sessions = {}
        broker.native_sessions = pool.sessions
        pool.runtimes = SimpleNamespace(select=lambda recipe: ('generation', {}, {}))
        async def runtime_build(*args):
            return 'build'
        pool.runtime_build = runtime_build
        broker.config['limits']['max_sessions'] = 2
        retired = []

        def resident(name, last_used):
            worker = SimpleNamespace(profile=name, state='READY', running=False, lease_count=0, last_used=last_used,
                                     reclamation_pending=False, device_reclamation_pending=False)
            worker.entry = {"execution": {"device": {"id": "cpu"}}, "load_memory_bytes": 256 * 1024**2}
            worker.resource = None
            async def retire(graceful):
                assert graceful
                retired.append(name)
                worker.state = 'UNLOADED'
            worker.kill = retire
            return worker

        guarded = resident('oldest', 1)
        if protected == 'pinned':
            broker.config['warm_profiles'] = ['oldest']
        elif protected == 'leased':
            guarded.lease_count = 1
        elif protected == 'running':
            guarded.running = True
        elif protected == 'loading':
            guarded.state = 'LOADING'
        else:
            guarded.reclamation_pending = True
        broker.sessions['oldest'] = guarded
        pool.sessions['idle'] = resident('idle', 2)
        model = {'recipe': 'test.v1', 'model_id': 'new', 'variants': [{
            'certified': True, 'memory_bytes': 256 * 1024**2, 'performance': {'inference_ms': 1, 'load_ms': 1},
            'execution': {'execution_id': 'new', 'implementation': 'build', 'device': {'id': 'cpu', 'type': 'cpu'}}}]}
        monkeypatch.setattr(native, 'discover', lambda: [SimpleNamespace(id='cpu', kind='cpu', accessible=True, memory_free=None)])
        async def start(self):
            self.state = 'READY'
            return self
        monkeypatch.setattr(native.NativeWorker, 'start', start)
        await pool.worker(model, {})
        assert retired == ['idle']
        assert guarded.state == ('LOADING' if protected == 'loading' else 'READY')
        pool.sessions['new'].lease_count = 1
        second = copy.deepcopy(model)
        second['variants'][0]['execution']['execution_id'] = 'second'
        with pytest.raises(Fault, match='slots are occupied'):
            await pool.worker(second, {})
        assert retired == ['idle']

    asyncio.run(exercise())


def test_worker_room_respects_service_cgroup_and_configured_ceiling(tmp_path):
    from system_inference.resources import WorkerResources
    mib = 1024 ** 2
    broker = supervisor()
    broker.resources = WorkerResources(False, tmp_path, 1024 * mib)
    broker.resources.parent_memory_max_bytes = 768 * mib
    assert broker.worker_memory_room() == (768 - 128) * mib
    broker.config['limits']['memory_bytes'] = 640 * mib
    assert broker.worker_memory_room() == (640 - 128) * mib


def test_tensor_load_can_evict_idle_natural_input_worker(monkeypatch):
    async def exercise():
        broker = supervisor()
        broker.config['limits']['max_sessions'] = 1
        idle = Worker(broker, 'natural')
        idle.state = 'READY'
        idle.entry = {'execution': {'device': {'id': 'cpu'}}}
        idle.variant = {'memory_bytes': 256 * 1024**2, 'device_memory_bytes': 0}
        broker.native_sessions = {'natural-execution': idle}
        async def start(self):
            self.state = 'READY'
            return self
        monkeypatch.setattr(Worker, 'start', start)
        result = await broker.get_worker(PROFILE)
        assert result.state == 'READY' and idle.state == 'UNLOADED'
    asyncio.run(exercise())

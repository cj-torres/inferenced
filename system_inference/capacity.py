"""Capacity estimates and eviction of unreferenced daemon-owned workers."""
from dataclasses import dataclass
from pathlib import Path
import asyncio
import time

from .hardware import discover, device_for, process_memory
from .protocol import Fault

MiB = 1024**2
GiB = 1024**3


def system_memory():
    try:
        values = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        return tuple(int(values[key].split()[0]) * 1024 for key in ("MemTotal", "MemAvailable"))
    except (OSError, ValueError, KeyError):
        return None, None


@dataclass(frozen=True)
class Load:
    execution: str
    ram: int
    device: str
    vram: int

    @classmethod
    def from_entry(cls, entry):
        execution = entry["execution"]
        identity = execution.get("execution_id") or entry["certificate"]["execution_id"]
        return cls(identity, entry.get("load_memory_bytes", entry.get("memory_bytes", 0)),
                   execution["device"].get("id", "cpu"), entry.get("device_memory_bytes", 0))


def all_workers(broker):
    return [*broker.sessions.values(), *getattr(broker, "native_sessions", {}).values()]


def idle(broker, worker):
    return (worker.state == "READY" and not worker.lease_count and not worker.running
            and not any(getattr(worker, "queues", {}).values()) and not broker.is_pinned(worker)
            and not worker.reclamation_pending and not worker.device_reclamation_pending)


def worker_device(worker):
    return worker.entry["execution"]["device"].get("id", "cpu")


def limits(broker):
    configured = broker.config["limits"]["memory_bytes"]
    outer = getattr(broker.resources, "memory_ceiling", None) or getattr(broker.resources, "parent_memory_max_bytes", None)
    cap = min(configured, outer) if outer else configured
    return cap, max(128 * MiB, min(GiB, cap // 20)), broker.config["limits"].get("device_memory_reserve", 512 * MiB)


def size(n):
    return f"{n / GiB:.2f} GiB"


def estimate(broker, load, devices, memory):
    cap, reserve, gpu_reserve = limits(broker)
    total, free = memory
    required = load.ram + reserve
    budget = broker.config.get("device_budgets", {}).get(load.device, 0)
    device = next((d for d in devices if d.id == load.device and d.accessible), None)
    result = dict(execution_id=load.execution, model_ram_bytes=load.ram, ram_headroom_bytes=reserve,
                  ram_limit_bytes=cap, available_ram_bytes=free, device_id=load.device,
                  model_device_bytes=load.vram, device_budget_bytes=budget, device_headroom_bytes=gpu_reserve,
                  available_device_bytes=device.memory_free if device else None)
    reason = None
    state = "fits_limits"
    if total is not None and required > total:
        reason = f"Estimated RAM including headroom is {size(required)}; physical RAM is {size(total)}. Use a smaller model or a larger host."
    elif required > cap:
        reason = f"Estimated load {size(load.ram)} plus {size(reserve)} headroom exceeds the {size(cap)} RAM ceiling. Set InferenceD memory_bytes and systemd MemoryMax to at least {size(required)} if the host has room."
    elif load.vram and device and device.memory_total is not None and load.vram + gpu_reserve > device.memory_total:
        reason = f"Estimated device allocation {size(load.vram)} plus {size(gpu_reserve)} headroom exceeds physical device memory {size(device.memory_total)}. Choose another execution or device."
    elif load.vram and load.vram > budget:
        reason = f"Execution needs {size(load.vram)} of device memory; its InferenceD device budget is {size(budget)}. Increase the device budget if physical memory permits."
    if reason:
        state = "exceeds_limits"
    elif free is not None and required > free:
        state, reason = "pressure", f"Estimated RAM with headroom is {size(required)}; {size(free)} is available. Wait for memory to free up."
    elif load.vram and device and device.memory_free is not None and load.vram + gpu_reserve > device.memory_free:
        state, reason = "pressure", f"Execution needs {size(load.vram + gpu_reserve)} of free device memory with headroom; {size(device.memory_free)} is available. Retry after GPU work finishes."
    return dict(result,state=state,message=reason or "Within configured limits; availability is checked again at admission.")


def model_report(broker, model):
    if model.get("legacy_profile_id"):
        entries = [e for e in broker.registry.candidates(model["legacy_profile_id"]) if device_for(e, broker.devices)]
    else:
        devices = {d.id for d in broker.devices if d.accessible}
        entries = [v for v in model.get("variants", ()) if v.get("certified") and v["execution"]["device"]["id"] in devices]
    memory = system_memory()
    resident = {Load.from_entry(getattr(w, "variant", w.entry)).execution for w in all_workers(broker) if w.state == "READY"}
    rows = []
    for entry in entries:
        load = Load.from_entry(entry)
        row = estimate(broker, load, broker.devices, memory)
        if load.execution in resident:
            row.update(state="resident", message="Execution is already loaded.")
        rows.append(row)
    return {"executions": rows, "exceeds_limits": bool(rows) and all(r["state"] == "exceeds_limits" for r in rows)}


async def make_room(broker, load):
    """Called under the admission lock for one candidate before starting a cold worker."""
    while True:
        row = estimate(broker, load, broker.devices, system_memory())
        if row["state"] == "exceeds_limits":
            raise Fault("RESOURCE_EXHAUSTED",row["message"],False)
        workers = all_workers(broker)
        slots = sum(w.state in ("READY","LOADING") for w in workers)
        held = sum(h.memory_bytes for h in broker.resources.handles.values() if not h.removed)
        held += sum(w.entry["load_memory_bytes"] for w in workers if w.state == "LOADING" and not w.resource)
        need = held + load.ram + row["ram_headroom_bytes"]
        message = row["message"] if row["state"] == "pressure" else None
        if need > row["ram_limit_bytes"]:
            message = f"Resident reservations plus this load and headroom need {size(need)}; the RAM ceiling is {size(row['ram_limit_bytes'])}. Wait for active models or increase memory_bytes and MemoryMax if RAM permits."
        device_pressure = False
        if load.vram:
            reserved = sum(getattr(w, "variant", w.entry).get("device_memory_bytes", 0)
                           for w in workers if worker_device(w) == load.device
                           and (w.state in ("READY", "LOADING") or w.device_reclamation_pending))
            reserved += sum(r["bytes"] for r in getattr(broker, "preparation_device_reservations", {}).values()
                            if r["device"] == load.device)
            free = row["available_device_bytes"]
            if free is None:
                raise Fault("RESOURCE_EXHAUSTED", "GPU free memory is unavailable. Check device telemetry before retrying.", True)
            device_pressure = free < load.vram + row["device_headroom_bytes"]
            if reserved + load.vram > row["device_budget_bytes"]:
                device_pressure = True
                message = f"GPU reservations including this model require {size(reserved + load.vram)}. The device budget is {size(row['device_budget_bytes'])}. Wait for active workers or raise the device budget if VRAM permits."
        if slots >= broker.config["limits"]["max_sessions"]:
            message = "InferenceD model slots are occupied. Wait for active requests or review max_sessions."
        if not message:
            return
        victims = [w for w in workers if idle(broker,w)]
        if device_pressure:
            victims = [w for w in victims if worker_device(w)==load.device]
        if not victims:
            raise Fault("RESOURCE_EXHAUSTED",message,True)
        victim = min(victims, key=lambda w: w.last_used)
        await victim.kill(graceful=True)
        if victim.reclamation_pending:
            raise Fault("RESOURCE_EXHAUSTED", "An idle worker was unloaded. Its RAM is still being reclaimed. Retry shortly.", True)
        if load.vram and victim.device_reclamation_pending:
            allocations = await asyncio.to_thread(process_memory)
            if allocations is None or any(pid in allocations for pid in victim.device_pids):
                raise Fault("RESOURCE_EXHAUSTED", "An idle worker was unloaded. Its GPU memory is still being reclaimed. Retry shortly.", True)
            victim.device_reclamation_pending = False
        if load.vram:
            broker.devices = await asyncio.to_thread(discover)


async def relieve_pressure(broker):
    """Sample after each hardware refresh and release at most one unused worker."""
    total, free = system_memory()
    low_ram = free is not None and free < max(GiB, total // 20)
    cap, headroom, gpu_margin = limits(broker)
    root = getattr(broker.resources, "root", None)
    if root is not None:
        try:
            low_ram |= int((root / "memory.current").read_text()) > cap - headroom
        except (OSError, ValueError):
            pass
    low_devices = {d.id for d in broker.devices if d.kind != "cpu" and d.accessible and
                   d.memory_free is not None and d.memory_free < max(gpu_margin, (d.memory_total or 0) // 20)}
    if low_ram or low_devices:
        async with broker.lock:
            victims = [w for w in all_workers(broker) if idle(broker,w) and time.monotonic() - w.last_used >= 2 and (low_ram or worker_device(w) in low_devices)]
            if victims:
                await min(victims,key=lambda w:w.last_used).kill(graceful=True)

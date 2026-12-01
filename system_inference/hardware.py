"""Read-only device discovery and measured placement policy.

Discovery is not model certification. No discovered device becomes callable
without a registry execution certificate and an operator resource budget.
"""
from __future__ import annotations

import csv
import dataclasses
import math
import os
import platform
import subprocess
import time
from pathlib import Path

from .protocol import Fault

MIB = 1024 ** 2


@dataclasses.dataclass(frozen=True)
class Device:
    id: str
    kind: str
    provider: str
    model: str
    driver: str
    index: int = 0
    memory_total: int | None = None
    memory_free: int | None = None
    utilization: float | None = None
    accessible: bool = True
    reason: str = "available; model certification required"


def discover():
    """Bounded vendor queries; no network, driver changes or model loading."""
    cpu = "unavailable"
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                cpu = line.split(':', 1)[1].strip()
                break
    except OSError:
        pass
    try:
        pressure = float(Path('/proc/pressure/cpu').read_text().split('avg10=')[1].split()[0])
    except (OSError, ValueError, IndexError):
        pressure = None
    devices = [Device('cpu', 'cpu', 'CPUExecutionProvider', cpu, 'userspace', utilization=pressure)]
    try:
        result = subprocess.run(
            ['/usr/bin/nvidia-smi', '--query-gpu=uuid,index,name,driver_version,memory.total,memory.free,utilization.gpu', '--format=csv,noheader,nounits'],
            stdin=subprocess.DEVNULL, capture_output=True, timeout=3, check=True,
            env={'PATH': '/usr/bin:/bin', 'LC_ALL': 'C'})
        if len(result.stdout) > 65536:
            raise ValueError('inventory exceeds limit')
        for row in list(csv.reader(result.stdout.decode().splitlines()))[:16]:
            uuid, index, name, driver, total, free, busy = [v.strip() for v in row]
            def number(v):
                try:
                    n = float(v)
                    return n if math.isfinite(n) and n >= 0 else None
                except ValueError:
                    return None
            total, free, busy = number(total), number(free), number(busy)
            devices.append(Device(uuid, 'gpu', 'CUDAExecutionProvider', name, driver, int(index),
                                  int(total*MIB) if total is not None else None,
                                  int(free*MIB) if free is not None else None, busy))
    except (OSError, ValueError, subprocess.SubprocessError):
        devices.append(Device('cuda-unavailable', 'gpu', 'CUDAExecutionProvider', 'unavailable', 'unavailable',
                              accessible=False, reason='CUDA device discovery unavailable'))
    # Linux exposes NPU nodes independently of a usable inference provider.
    # Record the distinction rather than guessing support from a PCI product.
    nodes = sorted(Path('/sys/class/accel').glob('accel*'))[:16]
    for node in nodes:
        try:
            vendor=(node/'device/vendor').read_text().strip()
            product=(node/'device/device').read_text().strip()
            driver=(node/'device/driver').resolve().name
            info=dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
            total=int(info['MemTotal'].split()[0])*1024;free=int(info['MemAvailable'].split()[0])*1024
            supported=vendor=='0x8086' and driver=='ivpu' and os.access('/dev/accel/'+node.name,os.R_OK|os.W_OK)
            devices.append(Device(node.name,'npu','OpenVINOExecutionProvider',vendor+':'+product,driver+':'+platform.release(),memory_total=total,memory_free=free,accessible=supported,
                reason='Intel NPU node; shared host memory; runtime/model certification required' if supported else 'unvalidated accelerator driver'))
        except (OSError,ValueError,KeyError):
            devices.append(Device(node.name,'npu','unvalidated',node.name,'unavailable',accessible=False,reason='accelerator node found; identity unavailable'))
    if not nodes:
        devices.append(Device('npu-unavailable', 'npu', 'unavailable', 'unavailable', 'unavailable',
                              accessible=False, reason='no Linux accelerator device discovered'))
    return devices


def process_memory():
    """CUDA allocation observations keyed by host PID; None means unavailable."""
    try:
        result = subprocess.run(
            ['/usr/bin/nvidia-smi', '--query-compute-apps=pid,gpu_uuid,used_gpu_memory', '--format=csv,noheader,nounits'],
            stdin=subprocess.DEVNULL, capture_output=True, timeout=3, check=True,
            env={'PATH': '/usr/bin:/bin', 'LC_ALL': 'C'})
        if len(result.stdout) > 65536:
            return None
        allocations = {}
        for row in csv.reader(result.stdout.decode().splitlines()):
            pid, device, memory = [v.strip() for v in row]
            allocations.setdefault(int(pid), {})[device] = int(memory)*MIB
        return allocations
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def device_for(entry, devices):
    execution = entry['execution']
    target = execution['device']
    if execution['provider'] == 'CPUExecutionProvider':
        return next((d for d in devices if d.kind == 'cpu' and d.accessible and d.model == target['model']), None)
    return next((d for d in devices if d.accessible and d.provider == execution['provider']
                 and d.id == target.get('id') and d.driver == target['driver'] and d.model == target['model']), None)


def placement_constraints(placement='auto', device_kind=None, graph_fallback=None):
    alias=placement if placement in ('cpu','gpu','npu') else None
    if alias and device_kind and alias!=device_kind:raise Fault('PROTOCOL_ERROR','Contradictory device requirements')
    kind=device_kind or alias
    if placement=='accelerator_required' and (kind=='cpu' or graph_fallback=='allow'):raise Fault('PROTOCOL_ERROR','Contradictory strict accelerator requirements')
    graph_fallback=graph_fallback or ('deny' if placement=='accelerator_required' else 'allow')
    return ('auto' if alias in ('gpu','npu') else placement),kind,graph_fallback


def choose(candidates, devices, *, placement='auto', device_kind=None,
           workload='interactive', sessions=None, budgets=None, reservations=None,
           reserve_bytes=512*MIB, now=None, graph_fallback=None, workload_hint=None):
    """Minimize measured completion cost among admissible certified executions.

The default interactive estimate represents one short query; background cost
amortizes a cold load over 32 measured microbatches. These are explicit policy
assumptions, not claims of globally optimal placement or power measurement.
"""
    sessions, budgets, reservations = sessions or {}, budgets or {}, reservations or {}
    if workload not in ('interactive', 'background'):
        raise Fault('PROTOCOL_ERROR', 'Unknown workload class')
    if device_kind not in (None, 'cpu', 'gpu', 'npu'):
        raise Fault('PROTOCOL_ERROR', 'Unknown device class')
    if placement not in ('auto', 'cpu', 'accelerator_preferred', 'accelerator_required'):
        raise Fault('PROTOCOL_ERROR', 'Unknown placement policy')
    placement,device_kind,graph_fallback=placement_constraints(placement,device_kind,graph_fallback)
    workload_hint=workload_hint or {}
    ranked, rejected = [], []
    for entry in candidates:
        execution = entry['execution']; eid = entry['certificate']['execution_id']
        kind = execution['device']['type']
        if device_kind and kind != device_kind or placement == 'cpu' and kind != 'cpu' or placement == 'accelerator_required' and kind == 'cpu':
            continue
        if graph_fallback=='deny' and execution.get('cpu_graph_fallback','deny') != 'deny':
            rejected.append('graph_fallback_not_permitted'); continue
        device = device_for(entry, devices)
        if device is None:
            rejected.append('device_unavailable'); continue
        resident = sessions.get(eid)
        memory = entry.get('device_memory_bytes', 0)
        if kind != 'cpu':
            budget = budgets.get(device.id, 0)
            own_reservation = memory if resident and resident.get('reserved') else 0
            if budget <= 0 or memory <= 0 or reservations.get(device.id, 0) + memory - own_reservation > budget:
                rejected.append('device_budget'); continue
            # Existing resident allocations already reduce free memory; charge
            # only a new load here. Never double-charge residency.
            if not resident or not resident.get('reserved'):
                if device.memory_free is None or device.memory_free < memory + reserve_bytes:
                    rejected.append('device_headroom'); continue
        measured = entry.get('performance')
        if measured is None:
            # Old single-execution registries are explicit legacy CPU support,
            # not benchmark competitors against measured accelerators.
            rejected.append('measurement_unavailable'); continue
        if measured['execution_id'] != eid:
            rejected.append('stale_measurement'); continue
        warm_ms = measured[workload + '_p95_ms']
        load_ms = 0 if resident and resident.get('ready') else measured['load_ms']
        queued_ms = resident.get('queued_ms', 0) if resident else 0
        # External GPU use is a bounded conservative estimate. It is displayed
        # as a heuristic; current utilization is not a throughput benchmark.
        pressure = 1 + min(device.utilization or 0, 100)/100
        factor=max(1,workload_hint.get('batch_size',1)/ (8 if workload=='background' else 1)) * max(1,workload_hint.get('tokens',32)/32)**2
        shape_basis=False
        shape_rows=[r for r in measured.get('shapes',[]) if r['tokens']>=workload_hint.get('tokens',32) and r['batch']>=workload_hint.get('batch_size',1 if workload=='interactive' else 8)]
        if shape_rows:
            row=min(shape_rows,key=lambda r:r['tokens']*r['batch'])
            warm_ms=row['p95_ms'];factor=1;shape_basis=True
        horizon=workload_hint.get('expected_runs',32 if workload=='background' else 1)
        cost = queued_ms + warm_ms * factor * pressure + load_ms/horizon
        ranked.append((cost, eid, entry, {'estimated_completion_ms': round(cost, 3),
                      'warm_p95_ms': warm_ms, 'cold_load_ms': load_ms,
                      'queue_estimate_ms': queued_ms, 'workload': workload,
                      'policy': 'balanced', 'basis': 'certified_shape_benchmark' if shape_basis else 'conservative_shape_scaling' if factor>1 else 'certified_benchmark_and_current_state',
                      'shape_cost_multiplier':factor,'expected_runs':horizon,'uncertainty':'heuristic; current contention and shape scaling are estimates',
                      'device_id': device.id, 'placement': kind}))
    if placement == 'accelerator_preferred':
        accelerated = [r for r in ranked if r[2]['execution']['device']['type'] != 'cpu']
        if accelerated:
            ranked = accelerated
    if not ranked:
        resource = any(r in ('device_budget', 'device_headroom') for r in rejected)
        raise Fault('RESOURCE_EXHAUSTED' if resource else 'BACKEND_UNAVAILABLE',
                    'No certified measured execution satisfies placement and resource policy', True)
    _, _, entry, reason = min(ranked, key=lambda r: (r[0], r[1]))
    reason['excluded_reasons']=sorted(set(rejected))
    reason['fallback'] = placement == 'accelerator_preferred' and reason['placement'] == 'cpu'
    return entry, reason

"""Per-worker cgroup-v2 containment inside a systemd-delegated service subtree.

No operation targets the host cgroup root or another service. Production startup
requires delegation; development explicitly reports uncontained fallback.
"""
from __future__ import annotations

import hashlib
import os
import re
import signal
import time
import uuid
from dataclasses import dataclass
from pathlib import Path


class ResourceError(RuntimeError):
    code = "RESOURCE_EXHAUSTED"
    retryable = False


@dataclass
class ResourceHandle:
    key: str
    path: Path | None
    memory_bytes: int
    pids: int
    contained: bool
    attached_pid: int | None = None
    removed: bool = False


class WorkerResources:
    def __init__(self, production: bool, state_dir, memory_budget_bytes: int):
        if type(production) is not bool or type(memory_budget_bytes) is not int or memory_budget_bytes < 64 * 1024**2:
            raise ResourceError("Invalid worker resource configuration")
        self.production = production
        self.state_dir = Path(state_dir)
        self.memory_budget_bytes = memory_budget_bytes
        self.contained = self.available = False
        self.reason = "not prepared"
        self.root = self.supervisor = None
        self.parent_memory_max_bytes = None
        self.handles = {}
        self.prepared = False

    @staticmethod
    def _write(path, value):
        with open(path, "w", encoding="ascii") as stream:
            stream.write(str(value))

    @staticmethod
    def _read(path):
        return Path(path).read_text(encoding="ascii").strip()

    @staticmethod
    def _self_group():
        unified = []
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            hierarchy, controllers, path = line.split(":", 2)
            if hierarchy == "0" and controllers == "":
                unified.append(path)
        if len(unified) != 1 or unified[0] == "/" or ".." in unified[0].split("/"):
            raise ResourceError("A dedicated unified cgroup is required")
        # systemd deployment uses the canonical Linux unified mount. A private
        # cgroup namespace with a different root must be configured separately.
        path = Path("/sys/fs/cgroup") / unified[0].lstrip("/")
        if path.resolve() != path or not (path / "cgroup.controllers").is_file():
            raise ResourceError("Canonical cgroup-v2 mount is unavailable")
        return path

    def prepare(self):
        if self.prepared:
            return self.status()
        self.prepared = True
        try:
            root = self._self_group()
            controllers = set(self._read(root / "cgroup.controllers").split())
            if not {"memory", "pids"} <= controllers:
                raise ResourceError("Delegated memory and pids controllers are required")
            if self._read(root / "cgroup.type") != "domain":
                raise ResourceError("A domain cgroup is required")
            if {int(pid) for pid in self._read(root / "cgroup.procs").split()} != {os.getpid()}:
                raise ResourceError("The supervisor requires a dedicated service cgroup")
            # Probe ownership/delegation by creating only a new child under this
            # process's own cgroup; do not broaden permissions or mount anything.
            leaf = root / ("supervisor-" + str(os.getpid()) + "-" + uuid.uuid4().hex[:8])
            leaf.mkdir(mode=0o700)
            self.root, self.supervisor = root, leaf
            self._write(leaf / "cgroup.procs", os.getpid())
            self._write(root / "cgroup.subtree_control", "+memory +pids")
            limit = self._read(root / "memory.max")
            if limit == "max" or int(limit) > self.memory_budget_bytes:
                # systemd normally sets MemoryMax outside the delegation. Some
                # development scopes delegate the limit too; narrow it if allowed.
                self._write(root / "memory.max", self.memory_budget_bytes)
                limit = self._read(root / "memory.max")
            if limit == "max" or not 0 < int(limit) <= self.memory_budget_bytes:
                raise ResourceError("The delegated service lacks a finite memory ceiling")
            self.parent_memory_max_bytes = int(limit)
            if self._read(root / "memory.oom.group") != "0":
                # Whole-service OOM grouping would defeat worker isolation.
                self._write(root / "memory.oom.group", "0")
            self._write(leaf / "memory.oom.group", "0")
            # Protect the small supervisor working set under sibling pressure;
            # the parent memory ceiling remains authoritative.
            self._write(leaf / "memory.low", min(128 * 1024**2, self.memory_budget_bytes // 8))
            if not {"memory", "pids"} <= set(self._read(root / "cgroup.subtree_control").split()):
                raise ResourceError("Delegated controllers did not activate")
            self.contained = self.available = True
            self.reason = "delegated cgroup-v2 memory and pids limits active"
        except (OSError, ValueError, ResourceError):
            self.reason = "delegated cgroup-v2 containment unavailable"
            if self.production:
                raise ResourceError("Production requires delegated per-worker memory and process containment") from None
        return self.status()

    def status(self):
        return {"contained": self.contained, "reason": self.reason, "parent_memory_max_bytes": self.parent_memory_max_bytes}

    @property
    def memory_ceiling(self):
        return min(self.memory_budget_bytes, self.parent_memory_max_bytes or self.memory_budget_bytes)

    def reserve(self, key, memory_bytes, pids=64):
        if not self.prepared:
            self.prepare()
        if not isinstance(key, str) or not 1 <= len(key) <= 512 or type(memory_bytes) is not int or not 16 * 1024**2 <= memory_bytes <= self.memory_budget_bytes or type(pids) is not int or not 4 <= pids <= 1024:
            raise ResourceError("Invalid worker resource reservation")
        if key in self.handles:
            raise ResourceError("Worker reservation already exists")
        if sum(h.memory_bytes for h in self.handles.values() if not h.removed) + memory_bytes > self.memory_ceiling:
            raise ResourceError("Worker memory reservations exceed the service budget")
        if not self.contained:
            if self.production:
                raise ResourceError("Production worker containment unavailable")
            handle = ResourceHandle(key, None, memory_bytes, pids, False)
            self.handles[key] = handle
            return handle
        path = self.root / ("worker-" + hashlib.sha256(key.encode()).hexdigest()[:16] + "-" + uuid.uuid4().hex[:8])
        path.mkdir(mode=0o700)
        try:
            self._write(path / "memory.max", memory_bytes)
            self._write(path / "memory.swap.max", 0)
            self._write(path / "memory.oom.group", 1)
            self._write(path / "pids.max", pids)
            for name, expected in (("memory.max", memory_bytes), ("memory.swap.max", 0), ("memory.oom.group", 1), ("pids.max", pids)):
                if self._read(path / name) != str(expected):
                    raise ResourceError("Worker resource control failed verification")
            handle = ResourceHandle(key, path, memory_bytes, pids, True)
            self.handles[key] = handle
            return handle
        except Exception:
            try:
                path.rmdir()
            except OSError:
                pass
            raise ResourceError("Cannot create the worker resource boundary") from None

    def _validate_handle(self, handle):
        if not isinstance(handle, ResourceHandle) or self.handles.get(handle.key) is not handle or handle.removed:
            raise ResourceError("Unknown or removed worker reservation")
        if handle.contained and (self.root is None or handle.path.parent != self.root or not handle.path.name.startswith("worker-")):
            raise ResourceError("Worker cgroup escaped the delegated boundary")

    def attach(self, handle, pid):
        """Attach a directly spawned child before opening its startup gate.

        The parent MUST spawn a fixed trampoline blocked on a pipe, call attach,
        and only then release the pipe. Attaching after ONNX import is too late.
        Children subsequently inherit the same cgroup, including bubblewrap's
        monitor and PID-namespace processes.
        """
        self._validate_handle(handle)
        if type(pid) is not int or pid <= 1 or pid == os.getpid() or handle.attached_pid is not None:
            raise ResourceError("Invalid worker attachment")
        try:
            # Only move our own direct child. /proc PID metadata can race exit,
            # which fails closed; the startup gate keeps the child alive.
            status = Path(f"/proc/{pid}/status").read_text()
            fields = dict(line.split(":", 1) for line in status.splitlines() if ":" in line)
            if int(fields["PPid"].strip()) != os.getpid() or int(fields["Uid"].split()[0]) != os.getuid():
                raise ResourceError("Worker must be a direct child of the supervisor identity")
            if handle.contained:
                self._write(handle.path / "cgroup.procs", pid)
                if pid not in {int(p) for p in self._read(handle.path / "cgroup.procs").split()}:
                    raise ResourceError("Worker cgroup attachment was not effective")
            handle.attached_pid = pid
        except (OSError, ValueError, KeyError):
            raise ResourceError("Worker exited before containment was established") from None
        return self.usage(handle)

    def usage(self, handle):
        self._validate_handle(handle)
        result = {"contained": handle.contained, "memory_limit_bytes": handle.memory_bytes, "pids_limit": handle.pids, "memory_current_bytes": None, "memory_peak_bytes": None, "pids_current": None, "memory_events": {}, "populated": False}
        if not handle.contained:
            return result
        try:
            result.update(memory_current_bytes=int(self._read(handle.path / "memory.current")), pids_current=int(self._read(handle.path / "pids.current")))
            try:
                result["memory_peak_bytes"] = int(self._read(handle.path / "memory.peak"))
            except FileNotFoundError:
                pass
            result["memory_events"] = {name: int(value) for name, value in (line.split() for line in self._read(handle.path / "memory.events").splitlines())}
            result["populated"] = dict(line.split() for line in self._read(handle.path / "cgroup.events").splitlines()).get("populated") == "1"
        except OSError:
            raise ResourceError("Worker resource accounting is unavailable") from None
        return result

    def kill(self, handle):
        self._validate_handle(handle)
        if not handle.contained:
            # Development watchdog owns ordinary subprocess/process-group kill;
            # return false instead of claiming cgroup resource reclamation.
            return {"contained": False, "kill_requested": False, "reclaimed": False}
        self._write(handle.path / "cgroup.kill", 1)
        return {"contained": True, "kill_requested": True, "reclaimed": not self.usage(handle)["populated"]}

    def remove(self, handle):
        self._validate_handle(handle)
        if handle.contained:
            if self.usage(handle)["populated"]:
                raise ResourceError("Cannot remove a populated worker cgroup")
            try:
                handle.path.rmdir()
            except OSError:
                raise ResourceError("Worker resources have not been reclaimed") from None
        handle.removed = True
        del self.handles[handle.key]
        return {"removed": True, "contained": handle.contained}

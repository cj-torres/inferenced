"""Bounded daemon-owned jobs and scoped mutation deduplication."""
from __future__ import annotations
import asyncio
from dataclasses import dataclass, field
import hashlib
import secrets
import time
from ..protocol import Fault
from ..registry import canonical

TERMINAL = {'SUCCEEDED', 'FAILED', 'CANCELLED', 'DEADLINE_EXCEEDED'}


@dataclass
class Job:
    id: str
    uid: int
    kind: str
    deadline: float
    state: str = 'QUEUED'
    revision: int = 1
    result: object = None
    error: object = None
    task: object = None
    completed: float | None = None
    released: bool = False
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    metadata: dict = field(default_factory=dict)
    cancelled: asyncio.Event = field(default_factory=asyncio.Event)

    def phase(self, value):
        if self.state in TERMINAL:
            return
        self.state = value
        self.revision += 1
        self.changed.set()
        if getattr(self, 'on_change', None):self.on_change()

    def public(self):
        return {'job_id': self.id, 'kind': self.kind, 'state': self.state,
                'revision': self.revision, 'remaining_ms': max(0, int((self.deadline-time.monotonic())*1000)),
                **self.metadata}


class Jobs:
    def __init__(self, *, per_uid=8, total=64):
        self.records = {}
        self.per_uid, self.total = per_uid, total
        self.closed = False

    def create(self, uid, kind, timeout_ms, operation, *, metadata=None, cleanup=None):
        self.expire()
        active = [j for j in self.records.values() if j.state not in TERMINAL]
        if self.closed or len(active) >= self.total or sum(j.uid == uid for j in active) >= self.per_uid:
            raise Fault('RESOURCE_EXHAUSTED', 'Active job quota exceeded', True)
        self.check_record_capacity(uid)
        job = Job('j_'+secrets.token_urlsafe(24), uid, kind, time.monotonic()+timeout_ms/1000)
        job.metadata = metadata or {}
        self.records[job.id] = job
        job.task = asyncio.create_task(self._run(job, operation, cleanup))
        # A task cancelled before its first instruction never enters _run's
        # finally block. Finalize it here as well, exactly once.
        job.task.add_done_callback(lambda task: self._finish(job, cleanup))
        return job

    def check_record_capacity(self, uid):
        if len(self.records) >= 512 or sum(j.uid == uid for j in self.records.values()) >= 64:
            raise Fault('RESOURCE_EXHAUSTED', 'Release retained jobs before submitting more')

    def _finish(self, job, cleanup):
        if job.completed is not None:
            return
        if job.state not in TERMINAL:
            job.error = {'code': 'CANCELLED', 'stage': job.state,
                         'message': 'Job cancelled', 'retryable': False}
            job.phase('CANCELLED')
        job.completed = time.monotonic()
        job.changed.set()
        if cleanup:
            cleanup(job.id)

    async def _run(self, job, operation, cleanup):
        try:
            async with asyncio.timeout_at(job.deadline):
                result = await operation(job)
            raw = canonical(result)
            if len(raw) > 4*1024**2-16384:
                raise Fault('OUTPUT_LIMIT', 'Task result exceeds its response budget')
            own = sum(len(canonical(j.result)) for j in self.records.values() if j.uid == job.uid and j.result is not None)
            total = sum(len(canonical(j.result)) for j in self.records.values() if j.result is not None)
            if own+len(raw) > 16*1024**2 or total+len(raw) > 64*1024**2:
                raise Fault('RESOURCE_EXHAUSTED', 'Retained result budget exceeded')
            job.result = result
            job.phase('SUCCEEDED')
        except TimeoutError:
            job.error = {'code': 'DEADLINE_EXCEEDED', 'stage': job.state, 'message': 'Job deadline exceeded', 'retryable': False}
            job.phase('DEADLINE_EXCEEDED')
        except asyncio.CancelledError:
            job.error = {'code': 'CANCELLED', 'stage': job.state, 'message': 'Job cancelled', 'retryable': False}
            job.phase('CANCELLED')
        except Exception as error:
            job.error = {'code': getattr(error, 'code', 'EXECUTION_FAILED'), 'stage': job.state,
                         'message': getattr(error, 'message', 'Task failed without publishing a usable result'),
                         'retryable': getattr(error, 'retryable', False)}
            job.phase('FAILED')
        finally:
            self._finish(job, cleanup)

    def owned(self, uid, token):
        self.expire()
        job = self.records.get(token)
        if not job or job.uid != uid:
            raise Fault('STALE_HANDLE', 'Job unavailable for this caller or server epoch')
        return job

    async def wait(self, uid, token, after, milliseconds):
        job = self.owned(uid, token)
        if job.revision <= after and job.state not in TERMINAL and milliseconds:
            job.changed.clear()
            # No await occurs between the revision check and clearing the flag.
            try:
                await asyncio.wait_for(job.changed.wait(), milliseconds/1000)
            except TimeoutError:
                pass
        return job.public()

    def cancel(self, uid, token):
        job = self.owned(uid, token)
        if job.state not in TERMINAL:
            job.cancelled.set()
            job.task.cancel()
        return job.public() | {'cancellation_requested': job.state not in TERMINAL}

    def release(self, uid, token):
        job = self.owned(uid, token)
        if job.state in TERMINAL:
            job.result = None
            job.released = True
        return {'released': job.released, 'state': job.state}

    def expire(self):
        now = time.monotonic()
        for token, job in list(self.records.items()):
            if job.completed is not None and now-job.completed > 300:
                self.records.pop(token)

    async def close(self):
        self.closed = True
        active = [j.task for j in self.records.values() if j.state not in TERMINAL]
        for task in active:
            task.cancel()
        await asyncio.gather(*active, return_exceptions=True)


class Deduplication:
    def __init__(self):
        self.records = {}

    def call(self, uid, method, key, arguments, operation):
        if not isinstance(key, str) or not 16 <= len(key) <= 96 or any(not (c.isascii() and (c.isalnum() or c in '._:-')) for c in key):
            raise Fault('PROTOCOL_ERROR', 'A bounded idempotency key is required')
        now = time.monotonic()
        self.records = {k: v for k, v in self.records.items() if v[0] > now}
        identity = (uid, method, key)
        digest = hashlib.sha256(canonical(arguments)).hexdigest()
        if identity in self.records:
            _, expected, result = self.records[identity]
            if digest != expected:
                raise Fault('PROTOCOL_ERROR', 'Idempotency key was reused with changed arguments')
            return result
        if len(self.records) >= 4096 or sum(k[0] == uid for k in self.records) >= 256:
            raise Fault('RESOURCE_EXHAUSTED', 'Mutation deduplication quota exceeded')
        result = operation()
        self.records[identity] = (now+1800, digest, result)
        return result

"""Private UID-owned, bounded and expiring encoded-input storage."""
from __future__ import annotations
import base64
import binascii
from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
import secrets
import time
import threading
import functools
from ..protocol import Fault, integer


def locked(method):
    @functools.wraps(method)
    def call(self, *args, **kwargs):
        with self.lock:
            return method(self, *args, **kwargs)
    return call


@dataclass
class Blob:
    id: str
    uid: int
    path: Path
    size: int
    hint: str
    expires: float
    offset: int = 0
    state: str = 'UPLOADING'
    sha256: str | None = None
    caller_reference: bool = True
    jobs: set = field(default_factory=set)
    last_offset: int | None = None
    last_digest: str | None = None

    def public(self):
        return {'blob_id': self.id, 'state': self.state, 'encoded_bytes': self.size,
                'offset': self.offset, 'expires_in_seconds': max(0, round(self.expires-time.monotonic())),
                'retained_by_jobs': bool(self.jobs)}


class Inputs:
    def __init__(self, root, *, blob_limit=64*1024**2, uid_limit=256*1024**2,
                 total_limit=1024**3, uid_count=16):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        if self.root.is_symlink() or self.root.stat().st_uid != os.geteuid():
            raise Fault('UNAUTHORIZED', 'Input spool must be privately owned')
        os.chmod(self.root, 0o700)
        # This directory contains only this service's transient opaque blobs.
        for path in self.root.glob('b_*'):
            if path.is_file() or path.is_symlink():
                path.unlink()
        self.blobs = {}
        self.lock = threading.RLock()
        self.blob_limit, self.uid_limit = blob_limit, uid_limit
        self.total_limit, self.uid_count = total_limit, uid_count

    @locked
    def begin(self, uid, size, hint):
        self.expire()
        if not integer(size, 1, self.blob_limit) or not isinstance(hint, str) or not 1 <= len(hint) <= 128:
            raise Fault('INPUT_LIMIT', 'Invalid encoded input declaration')
        own = [b for b in self.blobs.values() if b.uid == uid]
        if len(own) >= self.uid_count or sum(b.size for b in own)+size > self.uid_limit or sum(b.size for b in self.blobs.values())+size > self.total_limit:
            raise Fault('RESOURCE_EXHAUSTED', 'Input storage quota exceeded')
        token = 'b_'+secrets.token_urlsafe(24)
        path = self.root/token
        fd = os.open(path, os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW, 0o600)
        os.close(fd)
        blob = Blob(token, uid, path, size, hint, time.monotonic()+60)
        self.blobs[token] = blob
        return blob.public()

    @locked
    def owned(self, uid, token, *, committed=False, job_id=None):
        blob = self.blobs.get(token)
        if not blob or blob.uid != uid or (job_id not in blob.jobs if job_id else not blob.caller_reference):
            raise Fault('STALE_HANDLE', 'Input handle unavailable for this caller')
        if not blob.jobs and blob.expires < time.monotonic():
            self._remove(blob)
            raise Fault('STALE_HANDLE', 'Input handle expired')
        if committed and blob.state != 'COMMITTED':
            raise Fault('INPUT_NOT_READY', 'Input upload has not been committed')
        return blob

    @locked
    def chunk(self, uid, token, offset, encoded):
        blob = self.owned(uid, token)
        if blob.state != 'UPLOADING' or not integer(offset, 0, blob.size) or not isinstance(encoded, str) or len(encoded) > 174764:
            raise Fault('PROTOCOL_ERROR', 'Invalid upload chunk')
        try:
            data = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error):
            raise Fault('PROTOCOL_ERROR', 'Invalid base64 input chunk') from None
        if not 1 <= len(data) <= 131072:
            raise Fault('INPUT_LIMIT', 'Upload chunk exceeds its byte limit')
        digest = hashlib.sha256(data).hexdigest()
        if offset == blob.last_offset and digest == blob.last_digest:
            return blob.public()
        if offset != blob.offset or offset+len(data) > blob.size:
            raise Fault('PROTOCOL_ERROR', 'Upload offset or size conflict')
        fd = os.open(blob.path, os.O_WRONLY|os.O_NOFOLLOW)
        try:
            if os.fstat(fd).st_size != offset:
                raise Fault('PROFILE_MISMATCH', 'Input staging bytes changed')
            view = memoryview(data)
            while view:
                count = os.pwrite(fd, view, offset+len(data)-len(view))
                if count <= 0:
                    raise OSError('short input write')
                view = view[count:]
        finally:
            os.close(fd)
        blob.last_offset, blob.last_digest = offset, digest
        blob.offset += len(data)
        blob.expires = time.monotonic()+60
        return blob.public()

    @locked
    def commit(self, uid, token, size, expected=None):
        blob = self.owned(uid, token)
        if size != blob.size or blob.offset != size:
            raise Fault('PROTOCOL_ERROR', 'Input upload is incomplete')
        if expected is not None and (not isinstance(expected, str) or len(expected) != 64 or any(c not in '0123456789abcdef' for c in expected)):
            raise Fault('PROTOCOL_ERROR', 'Invalid input checksum')
        fd = os.open(blob.path, os.O_RDONLY|os.O_NOFOLLOW)
        with os.fdopen(fd, 'rb') as stream:
            if os.fstat(stream.fileno()).st_size != size:
                raise Fault('PROFILE_MISMATCH', 'Input size changed')
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if expected and expected != digest or blob.sha256 and blob.sha256 != digest:
            raise Fault('PROFILE_MISMATCH', 'Input integrity verification failed')
        blob.sha256, blob.state = digest, 'COMMITTED'
        blob.expires = time.monotonic()+600
        os.chmod(blob.path, 0o400)
        return blob.public()

    @locked
    def retain(self, uid, tokens, job_id):
        blobs = [self.owned(uid, token, committed=True) for token in set(tokens)]
        if sum(b.size for b in blobs) > 256*1024**2:
            raise Fault('INPUT_LIMIT', 'Request media exceeds aggregate limit')
        for blob in blobs:
            blob.jobs.add(job_id)
        return blobs

    @locked
    def release(self, uid, token):
        blob = self.blobs.get(token)
        if not blob:
            return {'released': True, 'retained_by_jobs': False}
        blob = self.owned(uid, token)
        blob.caller_reference = False
        retained = bool(blob.jobs)
        if not retained:
            self._remove(blob)
        return {'released': True, 'retained_by_jobs': retained}

    @locked
    def finish_job(self, job_id):
        for blob in list(self.blobs.values()):
            if job_id in blob.jobs:
                blob.jobs.remove(job_id)
                blob.expires = time.monotonic()+600
                if not blob.caller_reference and not blob.jobs:
                    self._remove(blob)

    def _remove(self, blob):
        blob.path.unlink(missing_ok=True)
        self.blobs.pop(blob.id, None)

    @locked
    def expire(self):
        for blob in list(self.blobs.values()):
            if not blob.jobs and blob.expires < time.monotonic():
                self._remove(blob)

    @locked
    def close(self):
        for blob in list(self.blobs.values()):
            self._remove(blob)

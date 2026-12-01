"""Receive a caller-opened regular file over a one-use local operator channel."""
import asyncio
import contextlib
import fcntl
import hashlib
import os
import re
import socket
import stat
import struct
import threading
import time

from .common import Fault


def receive(sources, uid, upload_id, address, cancel, deadline):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
        channel.settimeout(5)
        channel.connect('\0' + address)
        _, peer_uid, _ = struct.unpack('3i', channel.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
        if peer_uid != uid:
            raise Fault('UNAUTHORIZED', 'Asset descriptor peer differs from control caller')
        message, fds, flags, _ = socket.recv_fds(channel, 1, 1, socket.MSG_CMSG_CLOEXEC)
        with contextlib.ExitStack() as stack:
            for fd in fds:
                stack.callback(os.close, fd)
            if message != b'F' or flags & socket.MSG_CTRUNC or len(fds) != 1:
                raise Fault('PROTOCOL_ERROR', 'Expected one asset file descriptor')
            fd = fds[0]
            before = os.fstat(fd)
            if not stat.S_ISREG(before.st_mode) or fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE != os.O_RDONLY:
                raise Fault('PROTOCOL_ERROR', 'Asset descriptor must be read-only and regular')
            # Serialize against chunk, abort, release, and overlapping offers. The
            # caller can share an fd's offset, so all source reads are positional.
            with sources.lock:
                doc, file_id, upload = sources.upload(uid, upload_id)
                if upload['state'] == 'VERIFIED':
                    return {'state': 'VERIFIED', 'file_id': file_id, 'asset_id': upload_id, 'sha256': upload['sha256'], 'encoded_bytes': upload['size']}
                if upload['state'] != 'UPLOADING' or before.st_size != upload['size']:
                    raise Fault('SOURCE_CHANGED', 'Descriptor size differs from reserved inventory')
                entry = next(f for f in doc['files'] if f['file_id'] == file_id)
                dst = sources.path(doc['source_set_id']) / 'assets' / upload_id
                hasher, offset = hashlib.sha256(), 0
                # A failed transfer is still an unverified prefix. A repeated offer
                # starts at byte zero. The chunk protocol can resume that prefix.
                with os.fdopen(os.open(dst, os.O_WRONLY | os.O_NOFOLLOW), 'wb') as out:
                    out.truncate(0)
                    while offset < before.st_size:
                        if cancel.is_set() or time.monotonic() >= deadline:
                            raise Fault('CANCELLED', 'Asset descriptor transfer stopped')
                        data = os.pread(fd, min(4 * 1024**2, before.st_size - offset), offset)
                        if not data:
                            raise Fault('SOURCE_CHANGED', 'Asset shortened while transferring')
                        out.write(data)
                        hasher.update(data)
                        offset += len(data)
                    out.flush()
                    os.fsync(out.fileno())
                after = os.fstat(fd)
                checksum = hasher.hexdigest()
                if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                    raise Fault('SOURCE_CHANGED', 'Asset changed while transferring')
                if entry.get('upstream_sha256', checksum) != checksum:
                    raise Fault('INTEGRITY_MISMATCH', 'Transferred bytes differ from the pinned upstream digest')
                if cancel.is_set() or time.monotonic() >= deadline:
                    raise Fault('CANCELLED', 'Asset descriptor transfer stopped')
                dst.chmod(0o400)
                upload.update(state='VERIFIED', sha256=checksum, offset=offset)
                # Sources.upload returns a fresh upload object backed by doc.
                doc['availability_revision'] += 1
                sources.save(doc)
                return {'asset_id': upload_id, 'file_id': file_id, 'state': 'VERIFIED', 'sha256': checksum, 'encoded_bytes': offset}


def offer(control, uid, request):
    upload = request['upload_id']
    address = request['address']
    if not isinstance(address, str) or not re.fullmatch(r'inferenced\.asset\.[0-9a-f]{48}', address):
        raise Fault('PROTOCOL_ERROR', 'Invalid local asset rendezvous')
    # Validate ownership and quota reservation before contacting the peer.
    control.sources.upload(uid, upload)

    async def run(job):
        cancel = threading.Event()
        job.phase('TRANSFERRING')
        worker = asyncio.create_task(asyncio.to_thread(receive, control.sources, uid, upload, address, cancel, job.deadline))
        try:
            return await asyncio.shield(worker)
        finally:
            cancel.set()
            with contextlib.suppress(Exception):
                await worker

    return control.asset_jobs.create(uid, 'ASSET_TRANSFER', 7200 * 1000, run).public()

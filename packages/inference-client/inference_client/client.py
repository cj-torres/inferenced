"""Dependency-free protocol-2 client. Inputs are uploaded, never preprocessed here."""
from __future__ import annotations
import base64
import hashlib
import json
import os
from pathlib import Path
import secrets
import socket
import stat
import struct
import threading
import time
from .protocol import Fault, strict_loads
from .codec import canonical


class APIError(Fault):
    def __init__(self, error):
        super().__init__(error['code'], error.get('message','Request failed'), error.get('retryable',False))
        self.stage = error.get('stage')
        self.details = error


def locate(explicit=None, *, control=False):
    if explicit:
        path = explicit
    elif os.environ.get('INFERENCE_SOCKET'):
        path = os.environ['INFERENCE_SOCKET']
    else:
        settings = Path(os.environ.get('XDG_CONFIG_HOME',str(Path.home()/'.config')))/'system-inference/client.json'
        preferred = json.loads(settings.read_text()).get('socket') if settings.is_file() else None
        if preferred:
            path = preferred
        else:
            runtime = Path(os.environ.get('XDG_RUNTIME_DIR','/run/user/'+str(os.getuid())))
            choices = [runtime/'inferenced-0.4/inference.sock', runtime/'inferenced/inference.sock', runtime/'system-inference-0.3/inference.sock', runtime/'system-inference-broker/inference.sock', Path('/run/system-inference/inference.sock')]
            available = [str(p) for p in choices if p.exists() and stat.S_ISSOCK(p.stat().st_mode)]
            if len(available) != 1:
                raise Fault('SERVICE_UNAVAILABLE', 'Specify --socket; '+('multiple broker sockets are available' if available else 'no broker socket was found'))
            path = available[0]
    return str(Path(path).with_name('control.sock')) if control else str(path)


class API:
    def __init__(self, socket_path=None, *, control=False, timeout=5):
        self.path = locate(socket_path,control=control)
        self.socket = socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
        self.socket.settimeout(timeout)
        self.lock = threading.RLock()
        self.counter = 0
        self.version = 1
        self.instance = None
        try:
            self.socket.connect(self.path)
            response = self.call('hello',{'versions':[2,1]},timeout_ms=int(timeout*1000))
            if response.get('protocol_version') != 2:
                raise Fault('NOT_CERTIFIED','This daemon does not provide the protocol-2 terminal API')
            self.version = 2
            self.capabilities = set(response.get("capabilities", []))
        except Exception:
            self.socket.close()
            raise

    def _read(self, size, deadline):
        pieces = bytearray()
        while len(pieces) < size:
            remaining = deadline-time.monotonic()
            if remaining <= 0:raise TimeoutError('transport deadline')
            self.socket.settimeout(remaining)
            part = self.socket.recv(size-len(pieces))
            if not part:
                raise Fault('SERVICE_UNAVAILABLE','Daemon disconnected')
            pieces.extend(part)
        return bytes(pieces)

    def call(self, method, params=None, *, timeout_ms=5000):
        deadline = time.monotonic()+timeout_ms/1000
        if not self.lock.acquire(timeout=timeout_ms/1000):
            raise Fault('DEADLINE_EXCEEDED','Client deadline expired waiting for a connection')
        try:
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                raise Fault('DEADLINE_EXCEEDED','Client deadline expired')
            self.socket.settimeout(remaining)
            self.counter += 1
            rid = 'cli-'+str(self.counter)
            raw = canonical({'version':self.version,'request_id':rid,'method':method,'timeout_ms':min(timeout_ms,30000),'params':params or {}})
            if len(raw) > 262144:
                raise Fault('INPUT_LIMIT','Control frame exceeds its byte limit')
            self.socket.sendall(struct.pack('!I',len(raw))+raw)
            length = struct.unpack('!I',self._read(4,deadline))[0]
            if not 1 <= length <= 4194304:
                raise Fault('PROTOCOL_ERROR','Invalid daemon frame size')
            value = strict_loads(self._read(length,deadline).decode('utf-8','strict'))
            if not isinstance(value,dict) or type(value.get('version')) is not int or value.get('version')!=self.version or value.get('request_id')!=rid or type(value.get('ok')) is not bool:
                raise Fault('PROTOCOL_ERROR','Invalid daemon envelope')
            revision='catalogue_generation' if self.version==2 else 'registry_revision'
            expected={'version','request_id','ok','server_instance_id',revision,'data' if value['ok'] else 'error'}
            if set(value)!=expected or self.version==2 and (type(value[revision]) is not int or not 1<=value[revision]<=2**53-1):raise Fault('PROTOCOL_ERROR','Invalid daemon envelope fields')
            instance=value['server_instance_id']
            if not isinstance(instance,str) or not 1<=len(instance)<=256 or self.instance and self.instance!=instance:raise Fault('STALE_HANDLE','Daemon epoch changed')
            self.instance=instance
            if not value['ok']:
                error=value['error'];required={'code','message','retryable'}|({'stage'} if self.version==2 else set())
                if not isinstance(error,dict) or not required<=set(error) or set(error)-required-{'required_fields','job_id','retry_after_ms'}:raise Fault('PROTOCOL_ERROR','Invalid daemon error')
                if not isinstance(error['code'],str) or not 1<=len(error['code'])<=64 or not isinstance(error['message'],str) or len(error['message'])>512 or type(error['retryable']) is not bool:raise Fault('PROTOCOL_ERROR','Invalid daemon error fields')
                raise APIError(error)
            if not isinstance(value['data'],dict):raise Fault('PROTOCOL_ERROR','Daemon result must be an object')
            return value['data']
        except APIError:
            raise
        except (socket.timeout,TimeoutError) as error:
            self.socket.close()
            raise Fault('DEADLINE_EXCEEDED','Client transport deadline expired; inspect the job before retrying') from error
        except Fault:
            self.socket.close();raise
        except (OSError,ValueError,UnicodeError,KeyError,TypeError) as error:
            self.socket.close()
            raise Fault('PROTOCOL_ERROR','Malformed response or broken daemon connection') from error
        finally:
            self.lock.release()

    def upload(self, path, *, timeout=60):
        import mimetypes
        path = Path(path)
        fd = os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
        deadline = time.monotonic()+timeout
        def remaining():
            value = int((deadline-time.monotonic())*1000)
            if value <= 0:
                raise Fault('DEADLINE_EXCEEDED','Input upload deadline exceeded')
            return min(value,30000)
        token = None
        try:
            with os.fdopen(fd,'rb') as stream:
                before = os.fstat(stream.fileno())
                if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= 64*1024**2:
                    raise Fault('INPUT_LIMIT','Input must be a regular file within the encoded byte limit')
                result = self.call('input.begin',{'encoded_bytes':before.st_size,'media_type_hint':mimetypes.guess_type(path.name)[0] or 'application/octet-stream','idempotency_key':secrets.token_hex(16)},timeout_ms=remaining())
                token = result['blob_id']
                digest,offset = hashlib.sha256(),0
                while chunk := stream.read(131072):
                    digest.update(chunk)
                    result = self.call('input.chunk',{'blob_id':token,'offset':offset,'data_base64':base64.b64encode(chunk).decode('ascii')},timeout_ms=remaining())
                    offset += len(chunk)
                    if result.get('offset') != offset:
                        raise Fault('PROTOCOL_ERROR','Daemon acknowledged an unexpected upload offset')
                after = os.fstat(stream.fileno())
                if (before.st_size,before.st_mtime_ns,before.st_ino) != (after.st_size,after.st_mtime_ns,after.st_ino):
                    raise Fault('PROFILE_MISMATCH','Input changed during upload')
                self.call('input.commit',{'blob_id':token,'encoded_bytes':offset,'sha256':digest.hexdigest()},timeout_ms=remaining())
                return token
        except Exception:
            if token:
                try:self.call('input.release',{'blob_id':token})
                except Exception:pass
            raise

    def wait(self, token, *, timeout=600, registration=False):
        deadline = time.monotonic()+timeout
        prefix = 'registration' if registration else 'job'
        revision = 0
        while time.monotonic() < deadline:
            left = max(1,int((deadline-time.monotonic())*1000))
            state = self.call(prefix+'.wait',{'job_id':token,'after_revision':revision,'wait_ms':min(20000,max(0,left-500))},timeout_ms=min(25000,left))
            revision = state['revision']
            if state['state'] in ('SUCCEEDED','FAILED','CANCELLED','DEADLINE_EXCEEDED','REGISTERED','NEEDS_INPUT','NEEDS_EXPORT','NEEDS_ADAPTER'):
                result=self.call(prefix+'.result',{'job_id':token},timeout_ms=min(5000,max(1,int((deadline-time.monotonic())*1000))))
                if result.get('task') in ('embedding','scoring','transcription','generation','tensor'):
                    from .results import validate
                    validate(result,model_id=state.get('model_id'))
                return result
        raise Fault('DEADLINE_EXCEEDED','Stopped waiting; the daemon job may still be active')

    def close(self):
        self.socket.close()

    def __enter__(self):return self
    def __exit__(self,*args):self.close()

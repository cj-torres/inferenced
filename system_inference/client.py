"""Bounded, thread-safe v1 Unix-socket SDK. Texts are never included in errors."""
from __future__ import annotations

import json
import math
import re
import socket
import struct
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any

MAX_REQUEST = 256 * 1024
MAX_RESPONSE = 4 * 1024 * 1024


class InferenceError(Exception):
    def __init__(self, code: str, message: str, retryable: bool = False,
                 retry_after_ms: int | None = None):
        super().__init__(f"{code}: {message}")
        self.code, self.message = code, message
        self.retryable, self.retry_after_ms = retryable, retry_after_ms


def _invalid(message: str = "Invalid server response") -> InferenceError:
    return InferenceError("PROTOCOL_ERROR", message)


def _object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("Duplicate JSON key")
        out[key] = value
    return out


def _finite_float(raw):
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("Nonfinite number")
    return value


def _decode(payload: bytes) -> dict:
    try:
        result = json.loads(payload.decode("utf-8", "strict"), object_pairs_hook=_object, parse_float=_finite_float,
                            parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
        if not isinstance(result, dict):
            raise ValueError()
        return result
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise _invalid() from None


def _positive_timeout(timeout_ms: int) -> int:
    if type(timeout_ms) is not int or not 1 <= timeout_ms <= 60000:
        raise ValueError("timeout_ms must be an integer from 1 to 60000")
    return timeout_ms


@dataclass(frozen=True)
class EmbeddingResult:
    vectors: list[list[float]]
    profile_id: str
    bundle_id: str
    execution_id: str
    purpose: str
    dimension: int
    dtype: str
    normalization: str
    server_instance_id: str
    registry_revision: str | int
    receipt: dict[str, Any]

    def to_dict(self):
        return {**self.receipt, "vectors": self.vectors, "server_instance_id": self.server_instance_id,
                "registry_revision": self.registry_revision}

    @property
    def token_counts(self):
        return self.receipt.get("token_counts", [])

    @property
    def truncation_counts(self):
        return self.receipt.get("truncated_tokens", self.receipt.get("truncation_counts", []))


class _ResponseData(dict):
    def __init__(self, response):
        super().__init__(response["data"])
        self.server_instance_id = response["server_instance_id"]
        self.registry_revision = response["registry_revision"]


class _Pending:
    def __init__(self):
        self.ready = threading.Event()
        self.response = None
        self.error = None


class Client:
    """One authenticated connection. A closed/disconnected client never reconnects silently.

    Calls may run concurrently. A request_id supplied to request() can be cancelled
    by another thread. Leases belong to this connection and cannot be transferred.
    At most two retries occur, only for server-declared retryable errors, within the
    original monotonic deadline. Transport failures are reported without retry.
    """
    def __init__(self, socket_path: str = "/run/system-inference/inference.sock", *,
                 connect_timeout_ms: int = 3000, max_retries: int = 2):
        _positive_timeout(connect_timeout_ms)
        if type(max_retries) is not int or not 0 <= max_retries <= 2:
            raise ValueError("max_retries must be between zero and two")
        self.socket_path, self.max_retries = socket_path, max_retries
        self._write_lock = threading.Lock()
        self._lock = threading.Lock()
        self._pending: dict[str, _Pending] = {}
        self._closed = False
        self.server_instance_id = None
        self.registry_revision = None
        self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            self._socket.settimeout(connect_timeout_ms / 1000)
            self._socket.connect(socket_path)
            self._socket.settimeout(None)
        except OSError:
            self._socket.close()
            raise InferenceError("CONNECTION_LOST", "Cannot connect to inference service", True) from None
        self._reader = threading.Thread(target=self._read_loop, daemon=True,
                                        name="system-inference-client")
        self._reader.start()
        try:
            self.hello(timeout_ms=connect_timeout_ms)
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _read_exact(self, count):
        chunks = bytearray()
        while len(chunks) < count:
            part = self._socket.recv(count - len(chunks))
            if not part:
                raise EOFError()
            chunks.extend(part)
        return bytes(chunks)

    def _read_loop(self):
        try:
            while True:
                size = struct.unpack("!I", self._read_exact(4))[0]
                if not 1 <= size <= MAX_RESPONSE:
                    raise _invalid("Server frame exceeds response limit")
                response = _decode(self._read_exact(size))
                allowed = {"version", "request_id", "ok", "data", "error",
                           "server_instance_id", "registry_revision"}
                if set(response) - allowed or type(response.get("version")) is not int or response["version"] != 1:
                    raise _invalid()
                req_id = response.get("request_id")
                if not isinstance(req_id, str) or len(req_id) > 128 or type(response.get("ok")) is not bool:
                    raise _invalid()
                if response["ok"]:
                    if "error" in response or not isinstance(response.get("data"), dict):
                        raise _invalid()
                else:
                    err = response.get("error")
                    if "data" in response or not isinstance(err, dict) or set(err) - {"code", "message", "retryable", "retry_after_ms"}:
                        raise _invalid()
                    if not isinstance(err.get("code"), str) or len(err["code"]) > 64 or not isinstance(err.get("message"), str) or len(err["message"]) > 512 or type(err.get("retryable")) is not bool:
                        raise _invalid()
                    if "retry_after_ms" in err and (type(err["retry_after_ms"]) is not int or not 0 <= err["retry_after_ms"] <= 60000):
                        raise _invalid()
                instance = response.get("server_instance_id")
                revision = response.get("registry_revision")
                if not isinstance(instance, str) or not 1 <= len(instance) <= 256 or type(revision) not in (str, int):
                    raise _invalid()
                with self._lock:
                    if self.server_instance_id is not None and self.server_instance_id != instance:
                        raise InferenceError("STALE_SERVER_INSTANCE", "Server identity changed")
                    self.server_instance_id, self.registry_revision = instance, revision
                    pending = self._pending.get(req_id)
                if pending is not None:  # Late replies to local deadlines are intentionally discarded.
                    pending.response = response
                    pending.ready.set()
        except BaseException as exc:
            err = exc if isinstance(exc, InferenceError) else InferenceError("CONNECTION_LOST", "Inference connection closed", True)
            self._fail_connection(err)

    def _fail_connection(self, error):
        with self._lock:
            self._closed = True
            for pending in self._pending.values():
                pending.error = error
                pending.ready.set()
        try:
            self._socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self._socket.close()

    def close(self):
        self._fail_connection(InferenceError("CONNECTION_LOST", "Client is closed"))
        if self._reader is not threading.current_thread():
            self._reader.join(timeout=1)

    disconnect = close

    def request(self, method: str, params: dict, *, timeout_ms: int = 3000,
                request_id: str | None = None, retries: bool = True) -> dict:
        _positive_timeout(timeout_ms)
        deadline = time.monotonic() + timeout_ms / 1000
        if request_id is not None and (not isinstance(request_id, str) or not 1 <= len(request_id) <= 128):
            raise ValueError("Invalid request ID")
        attempts = self.max_retries if retries else 0
        for attempt in range(attempts + 1):
            remaining = int((deadline - time.monotonic()) * 1000)
            if remaining < 1:
                raise InferenceError("DEADLINE_EXCEEDED", "Client deadline elapsed", True)
            req_id = request_id or uuid.uuid4().hex
            try:
                return self._once(method, params, remaining, req_id, deadline)
            except InferenceError as exc:
                # A supplied ID is stable for cancellation and is never automatically reused.
                if request_id is not None or not exc.retryable or attempt == attempts or exc.code in {"CONNECTION_LOST", "PROTOCOL_ERROR", "STALE_SERVER_INSTANCE", "DEADLINE_EXCEEDED"}:
                    raise
                backoff = max(0.025 * (2 ** attempt), (exc.retry_after_ms or 0) / 1000)
                if time.monotonic() + backoff >= deadline:
                    raise
                time.sleep(backoff)
        raise AssertionError("unreachable")

    def _once(self, method, params, timeout_ms, req_id, deadline):
        try:
            payload = json.dumps({"version": 1, "request_id": req_id, "method": method,
                                  "params": params, "timeout_ms": timeout_ms},
                                 ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8", "strict")
        except (ValueError, TypeError, UnicodeError):
            raise ValueError("Request is not valid UTF-8 JSON") from None
        if len(payload) > MAX_REQUEST:
            raise InferenceError("INPUT_TOO_LARGE", "Request exceeds wire limit")
        pending = _Pending()
        with self._lock:
            if self._closed:
                raise InferenceError("CONNECTION_LOST", "Client is closed", True)
            if req_id in self._pending:
                raise ValueError("Request ID is already outstanding")
            if len(self._pending) >= 64:
                raise InferenceError("QUEUE_FULL", "Client outstanding-request limit reached", True)
            self._pending[req_id] = pending
        try:
            left = max(0.0, deadline - time.monotonic())
            if not self._write_lock.acquire(timeout=left):
                raise InferenceError("DEADLINE_EXCEEDED", "Client deadline elapsed", True)
            try:
                # send with a local bounded select loop; do not change reader socket timeout.
                import select
                view = memoryview(struct.pack("!I", len(payload)) + payload)
                while view:
                    left = deadline - time.monotonic()
                    if left <= 0 or not select.select([], [self._socket], [], left)[1]:
                        self._fail_connection(InferenceError("CONNECTION_LOST", "Request write timed out", True))
                        raise InferenceError("DEADLINE_EXCEEDED", "Client deadline elapsed", True)
                    try:
                        sent = self._socket.send(view, socket.MSG_DONTWAIT | socket.MSG_NOSIGNAL)
                    except BlockingIOError:
                        continue
                    if not sent:
                        raise OSError()
                    view = view[sent:]
            except (OSError, ValueError):
                self._fail_connection(InferenceError("CONNECTION_LOST", "Request write failed", True))
                raise InferenceError("CONNECTION_LOST", "Request write failed", True) from None
            finally:
                self._write_lock.release()
            if not pending.ready.wait(max(0.0, deadline - time.monotonic())):
                # A late acquire reply could contain a lease we never received.
                # Disconnect releases it, including when server receipt/scheduling
                # shifted its local deadline beyond this caller's overall deadline.
                if method == "acquire":
                    self._fail_connection(InferenceError("CONNECTION_LOST", "Acquire outcome was not received", True))
                raise InferenceError("DEADLINE_EXCEEDED", "Client deadline elapsed", True)
            if pending.error:
                raise pending.error
            response = pending.response
            if not response["ok"]:
                e = response["error"]
                raise InferenceError(e["code"], e["message"], e["retryable"], e.get("retry_after_ms"))
            return _ResponseData(response)
        finally:
            with self._lock:
                self._pending.pop(req_id, None)

    def hello(self, *, timeout_ms=3000):
        result = self.request("hello", {"versions": [1]}, timeout_ms=timeout_ms)
        if result.get("version", result.get("selected_version")) != 1:
            raise _invalid("Server did not negotiate protocol version 1")
        return result

    def list_profiles(self, *, offset=0, limit=32, timeout_ms=3000):
        return self.request("list_profiles", {"offset": offset, "limit": limit}, timeout_ms=timeout_ms)

    def describe_profile(self, profile_id, *, timeout_ms=3000):
        return self.request("describe_profile", {"profile_id": profile_id}, timeout_ms=timeout_ms)

    def resolve_profile(self, name, *, timeout_ms=3000):
        return self.request('resolve_profile', {'name':name}, timeout_ms=timeout_ms)

    def load(self, profile_id: str, placement="auto", service_class="interactive", *, timeout_ms=60000,
             device_kind=None, cpu_graph_fallback=None, workload=None):
        _positive_timeout(timeout_ms)
        deadline = time.monotonic() + timeout_ms / 1000
        if not isinstance(profile_id,str):raise ValueError('Expected model name or profile ID')
        if not profile_id.startswith('sha256:'):
            resolved=self.resolve_profile(profile_id,timeout_ms=timeout_ms)
            profile_id=resolved.get('profile_id')
            if not isinstance(profile_id,str) or not re.fullmatch(r'sha256:[0-9a-f]{64}',profile_id):raise _invalid('Invalid name resolution')
        remaining=int((deadline-time.monotonic())*1000)
        if remaining<1:raise InferenceError('DEADLINE_EXCEEDED','Client deadline elapsed',True)
        description = self.describe_profile(profile_id, timeout_ms=remaining)
        remaining = int((deadline - time.monotonic()) * 1000)
        if remaining < 1:
            raise InferenceError("DEADLINE_EXCEEDED", "Client deadline elapsed", True)
        params={'profile_id':profile_id,'placement':placement,'service_class':service_class}
        for key,value in [('device_kind',device_kind),('cpu_graph_fallback',cpu_graph_fallback),('workload',workload)]:
            if value is not None:params[key]=value
        receipt = self.request('acquire',params,timeout_ms=remaining)
        try:
            return Model(self, profile_id, description, receipt)
        except InferenceError:
            # A malformed acquire receipt cannot safely be released by its token.
            # Closing the connection revokes any unreturned lease server-side.
            self.close()
            raise

    acquire = load

    def renew(self, lease, *, timeout_ms=3000):
        return self.request("renew", {"lease": lease}, timeout_ms=timeout_ms)

    def release(self, lease, *, timeout_ms=3000):
        return self.request("release", {"lease": lease}, timeout_ms=timeout_ms)

    def cancel(self, request_id, *, timeout_ms=3000):
        return self.request("cancel", {"request_id": request_id}, timeout_ms=timeout_ms, retries=False)

    def get_status(self, *, lease=None, request_id=None, timeout_ms=3000):
        params = {}
        if lease is not None:
            params["lease"] = lease
        if request_id is not None:
            params["request_id"] = request_id
        return self.request("get_status", params, timeout_ms=timeout_ms)


class Model:
    def __init__(self, client, profile_id, description, receipt):
        self.client, self.profile_id, self.description = client, profile_id, description
        self.receipt = receipt
        self.server_instance_id = getattr(receipt, "server_instance_id", client.server_instance_id)
        if receipt.get("profile_id") != profile_id:
            raise _invalid("Acquired profile mismatch")
        for key in ("lease", "bundle_id", "execution_id"):
            if not isinstance(receipt.get(key), str) or not receipt[key]:
                raise _invalid("Incomplete acquire receipt")
        self.lease, self._released = receipt["lease"], False
        contract = description.get("contract", description.get("profile", description))
        self.contract = contract
        self.task=contract.get('task','text_embedding')
        if self.task=='onnx_tensor':
            from .tensors import validate_contract
            try:validate_contract(contract)
            except Exception:raise _invalid('Invalid tensor model contract') from None
            if receipt.get('task')!='onnx_tensor':raise _invalid('Acquired task mismatch')
            return
        self.dimension = contract.get("dimension")
        self.dtype = contract.get("dtype", contract.get("output_dtype"))
        self.normalization = contract.get("normalization", contract.get("output_normalization"))
        self.norm_tolerance = contract.get("reference", {}).get("norm_tolerance", 0.001)
        if type(self.norm_tolerance) not in (float, int) or not 0 < self.norm_tolerance <= 0.01:
            raise _invalid("Invalid normalization tolerance")
        if type(self.dimension) is not int or not 1 <= self.dimension <= 4096 or self.dtype != "float32" or self.normalization not in {"l2", "none"}:
            raise _invalid("Unsupported embedding contract")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        try:
            self.release()
        except InferenceError:
            if exc_type is None:
                raise

    def run(self, tensors, *, timeout_ms=3000, request_id=None):
        if self._released:raise InferenceError('LEASE_EXPIRED','Model lease has been released')
        if self.task!='onnx_tensor':raise InferenceError('PROFILE_MISMATCH','Use embed for an embedding profile')
        from .tensors import validate_tensors, from_array
        prepared={name:(value if isinstance(value,dict) else from_array(value)) for name,value in tensors.items()}
        validate_tensors(prepared,self.contract['inputs'])
        result=self.client.request('run',{'lease':self.lease,'profile_id':self.profile_id,'tensors':prepared},timeout_ms=timeout_ms,request_id=request_id)
        for key in ('profile_id','bundle_id','execution_id','task'):
            if result.get(key)!=self.receipt.get(key):raise _invalid('Tensor receipt differs from lease')
        try:validate_tensors(result.get('outputs'),self.contract['outputs'])
        except Exception:raise _invalid('Invalid tensor result') from None
        return result

    def embed(self, texts, purpose="query", *, timeout_ms=3000, request_id=None):
        if self.task!='text_embedding':raise InferenceError('PROFILE_MISMATCH','Use run for a tensor profile')
        if self._released:
            raise InferenceError("LEASE_EXPIRED", "Model lease has been released")
        if not isinstance(texts, (list, tuple)) or not texts or any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("texts must contain nonempty strings")
        if purpose not in {"query", "document"}:
            raise ValueError("purpose must be query or document")
        result = self.client.request("embed", {"lease": self.lease, "profile_id": self.profile_id,
                                              "purpose": purpose, "texts": list(texts)},
                                     timeout_ms=timeout_ms, request_id=request_id)
        for key, value in (("profile_id", self.profile_id), ("bundle_id", self.receipt["bundle_id"]),
                           ("execution_id", self.receipt["execution_id"]), ("purpose", purpose),
                           ("dimension", self.dimension), ("dtype", self.dtype),
                           ("normalization", self.normalization)):
            if result.get(key) != value:
                raise _invalid("Embedding receipt does not match lease and contract")
        if type(result.get("dimension")) is not int:
            raise _invalid("Embedding dimension is not an integer")
        vectors = result.get("vectors")
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise _invalid("Embedding cardinality mismatch")
        counts = result.get("token_counts")
        truncated = result.get("truncated_tokens", result.get("truncation_counts"))
        for values in (counts, truncated):
            if not isinstance(values, list) or len(values) != len(texts) or any(type(v) is not int or not 0 <= v <= 8192 for v in values):
                raise _invalid("Invalid token counts")
        if sum(counts) + sum(truncated) > 8192:
            raise _invalid("Aggregate token limit mismatch")
        overflow = self.contract.get("purposes", {}).get(purpose, {}).get("overflow", "reject" if purpose == "document" else "truncate_right")
        if overflow == "reject" and any(truncated):
            raise _invalid("Unexpected input truncation")
        validated = []
        for row in vectors:
            if not isinstance(row, list) or len(row) != self.dimension:
                raise _invalid("Embedding dimension mismatch")
            floats = []
            for value in row:
                if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 3.4028234663852886e38:
                    raise _invalid("Embedding contains an invalid float32 value")
                floats.append(struct.unpack("!f", struct.pack("!f", value))[0])
            if self.normalization == "l2" and abs(math.sqrt(sum(v * v for v in floats)) - 1.0) > self.norm_tolerance:
                raise _invalid("Embedding normalization mismatch")
            validated.append(floats)
        return EmbeddingResult(validated, self.profile_id, result["bundle_id"], result["execution_id"],
                               purpose, self.dimension, self.dtype, self.normalization,
                               getattr(result, "server_instance_id", self.server_instance_id),
                               getattr(result, "registry_revision", self.client.registry_revision), result)

    def renew(self, *, timeout_ms=3000):
        result = self.client.renew(self.lease, timeout_ms=timeout_ms)
        self.receipt.update(result)
        return result

    def release(self, *, timeout_ms=3000):
        if self._released:
            return {"released": True}
        result = self.client.release(self.lease, timeout_ms=timeout_ms)
        self._released = True
        return result

"""The same adversarial wire/lease fixtures exercise both SDK implementations."""
import concurrent.futures
import json
import socket
import struct
import subprocess
import threading
import time
from pathlib import Path

import pytest

from system_inference.client import Client, InferenceError, _decode

PROFILE = "sha256:test"
ROOT = Path(__file__).resolve().parents[1]


class FixtureServer:
    def __init__(self, path, mode="normal"):
        self.path = str(path)
        self.mode = mode
        self.requests = []
        self.error = None
        self.stop = threading.Event()
        self.started_embed = threading.Event()
        self.disconnected = threading.Event()
        self.active_leases = 0
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.bind(self.path)
        self.sock.listen()
        self.sock.settimeout(0.1)
        self.connection = None
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.stop.set()
        if self.connection:
            try:
                self.connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        self.sock.close()
        self.thread.join(timeout=2)
        assert self.error is None, self.error

    def receive(self, conn, count):
        result = bytearray()
        while len(result) < count:
            data = conn.recv(count-len(result))
            if not data:
                raise EOFError()
            result.extend(data)
        return bytes(result)

    def send(self, conn, req, data=None, error=None, instance="fixture-instance"):
        response = {"version": 1, "request_id": req["request_id"], "ok": error is None,
                    "server_instance_id": instance, "registry_revision": 1}
        response["error" if error else "data"] = error or data
        payload = json.dumps(response, separators=(",", ":"), ensure_ascii=False).encode()
        if req["method"] == "embed":
            if self.mode == "duplicate":
                payload = payload.replace(b'"version":1', b'"version":1,"\\u0076ersion":1')
            if self.mode == "oversize":
                conn.sendall(struct.pack("!I", 4*1024*1024+1))
                return
            if self.mode == "nonfinite":
                payload = payload.replace(b'"vectors":[[1.0,0.0]]', b'"vectors":[[1e999,0.0]]')
            if self.mode == "version_float":
                payload = payload.replace(b'"version":1', b'"version":1.0')
            if self.mode == "version":
                payload = payload.replace(b'"version":1', b'"version":2')
        # Fragment both the header and body to test incremental framing.
        frame = struct.pack("!I", len(payload)) + payload
        for start in range(0, len(frame), 17):
            conn.sendall(frame[start:start+17])

    def run(self):
        try:
            while not self.stop.is_set():
                try:
                    conn, _ = self.sock.accept()
                    break
                except socket.timeout:
                    continue
            else:
                return
            self.connection = conn
            deferred = None
            with conn:
                while not self.stop.is_set():
                    n = struct.unpack("!I", self.receive(conn, 4))[0]
                    assert 0 < n <= 256*1024
                    req = json.loads(self.receive(conn, n))
                    self.requests.append(req)
                    assert set(req) == {"version", "request_id", "method", "params", "timeout_ms"}
                    assert req["version"] == 1 and 1 <= req["timeout_ms"] <= 60000
                    method, params = req["method"], req["params"]
                    if method == "hello":
                        assert params == {"versions": [1]}
                        self.send(conn, req, {"version": 1, "limits": {}})
                    elif method == "describe_profile":
                        self.send(conn, req, {"profile_id": PROFILE, "contract": {"dimension": 2, "dtype": "float32", "normalization": "l2"}})
                    elif method == "acquire":
                        assert params["profile_id"] == PROFILE
                        self.active_leases = 1
                        if self.mode == "late_acquire":
                            time.sleep(.15)
                        self.send(conn, req, {"lease": "opaque-lease", "profile_id": PROFILE,
                                              "bundle_id": "bundle", "execution_id": "execution", "expires_in_ms": 300000})
                    elif method == "embed":
                        assert params["lease"] == "opaque-lease" and params["profile_id"] == PROFILE
                        self.started_embed.set()
                        if self.mode == "disconnect":
                            return
                        if self.mode in {"cancel", "out_of_order"}:
                            deferred = req
                            continue
                        if self.mode == "timeout":
                            self.stop.wait(1)
                            continue
                        if self.mode == "retry" and sum(r["method"] == "embed" for r in self.requests) == 1:
                            self.send(conn, req, error={"code": "QUEUE_FULL", "message": "Queue busy", "retryable": True, "retry_after_ms": 30})
                            continue
                        result = self.embedding(params)
                        self.send(conn, req, result, instance="changed-instance" if self.mode == "instance" else "fixture-instance")
                    elif method == "cancel":
                        assert deferred and params["request_id"] == deferred["request_id"]
                        self.send(conn, req, {"cancellation_requested": True})
                        self.send(conn, deferred, error={"code": "CANCELLED", "message": "Cancelled", "retryable": False})
                        deferred = None
                    elif method == "get_status":
                        self.send(conn, req, {"ready": True})
                        if deferred:
                            self.send(conn, deferred, self.embedding(deferred["params"]))
                            deferred = None
                    elif method in {"release", "renew"}:
                        assert params["lease"] == "opaque-lease"
                        self.send(conn, req, {"released": True} if method == "release" else {"expires_in_ms": 300000})
                    else:
                        raise AssertionError(method)
        except (EOFError, ConnectionResetError, BrokenPipeError):
            pass
        except OSError as exc:
            if not self.stop.is_set():
                self.error = exc
        except BaseException as exc:
            self.error = exc
        finally:
            self.active_leases = 0
            self.disconnected.set()

    def embedding(self, params):
        data = {"profile_id": PROFILE, "bundle_id": "bundle", "execution_id": "execution",
                "purpose": params["purpose"], "dimension": 2, "dtype": "float32", "normalization": "l2",
                "vectors": [[1.0, 0.0] for _ in params["texts"]],
                "token_counts": [3 for _ in params["texts"]], "truncated_tokens": [0 for _ in params["texts"]]}
        if self.mode == "wrong_profile":
            data["profile_id"] = "different"
        elif self.mode == "wrong_bundle":
            data["bundle_id"] = "different"
        elif self.mode == "wrong_execution":
            data["execution_id"] = "different"
        elif self.mode == "wrong_purpose":
            data["purpose"] = "document"
        elif self.mode == "wrong_dimension":
            data["vectors"] = [[1.0]]
        elif self.mode == "wrong_count":
            data["vectors"] = []
        elif self.mode == "wrong_norm":
            data["vectors"] = [[2.0, 0.0]]
        elif self.mode == "float_overflow":
            data["vectors"] = [[1e39, 0.0]]
        elif self.mode == "missing_counts":
            data.pop("token_counts")
        elif self.mode == "floating_counts":
            data["token_counts"] = [3.0]
        elif self.mode == "bad_counts":
            data["token_counts"] = [-1]
        elif self.mode == "token_overflow":
            data["truncated_tokens"] = [8192]
        return data


@pytest.fixture(scope="session")
def c_harness(tmp_path_factory):
    target = tmp_path_factory.mktemp("c-sdk") / "harness"
    subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-Wno-misleading-indentation", "-O2",
                    "-I", str(ROOT/"c"), str(ROOT/"tests/client_harness.c"), str(ROOT/"c/system_inference.c"),
                    "-lpthread", "-lm", "-o", str(target)], check=True, capture_output=True)
    return target


def test_python_roundtrip_and_release(tmp_path):
    with FixtureServer(tmp_path/"sock") as server:
        with Client(server.path) as client:
            with client.load(PROFILE) as model:
                result = model.embed(["Unicode café 日本語", "second"], purpose="document")
                assert result.vectors == [[1.0, 0.0], [1.0, 0.0]]
                assert result.to_dict()["profile_id"] == PROFILE
                assert result.token_counts == [3, 3]
                assert model.renew()["expires_in_ms"] == 300000
            assert model.release() == {"released": True}
            with pytest.raises(InferenceError, match="LEASE_EXPIRED"):
                model.embed(["after release"])
    assert sum(r["method"] == "release" for r in server.requests) == 1


BAD = [(mode, "STALE_SERVER_INSTANCE" if mode == "instance" else "CONNECTION_LOST" if mode == "disconnect" else "PROTOCOL_ERROR")
       for mode in ("duplicate", "oversize", "nonfinite", "version", "instance", "disconnect", "wrong_profile",
                    "wrong_bundle", "wrong_execution", "wrong_purpose", "wrong_dimension", "wrong_count", "wrong_norm", "float_overflow",
                    "missing_counts", "bad_counts", "token_overflow", "version_float", "floating_counts")]


@pytest.mark.parametrize("mode,code", BAD)
def test_python_rejects_invalid_results(tmp_path, mode, code):
    with FixtureServer(tmp_path/"sock", mode) as server:
        with Client(server.path) as client:
            model = client.load(PROFILE)
            with pytest.raises(InferenceError) as caught:
                model.embed(["Unicode café 日本語"])
            assert caught.value.code == code
            assert "日本語" not in str(caught.value)


@pytest.mark.parametrize("mode,code", BAD + [("normal", "OK"), ("retry", "OK"), ("cancel", "CANCELLED"), ("invalid_utf8", "INPUT_TOO_LARGE")])
def test_c_uses_same_wire_fixtures(tmp_path, c_harness, mode, code):
    with FixtureServer(tmp_path/"sock", mode) as server:
        result = subprocess.run([str(c_harness), server.path, mode, code], capture_output=True, text=True, timeout=8)
        assert result.returncode == 0, result.stdout + result.stderr


def test_python_concurrent_cancel(tmp_path):
    with FixtureServer(tmp_path/"sock", "cancel") as server:
        with Client(server.path) as client:
            model = client.load(PROFILE)
            with concurrent.futures.ThreadPoolExecutor() as pool:
                future = pool.submit(model.embed, ["private input"], request_id="cancel-me")
                assert server.started_embed.wait(1)
                assert client.cancel("cancel-me")["cancellation_requested"]
                with pytest.raises(InferenceError, match="CANCELLED"):
                    future.result(1)


def test_python_out_of_order_demultiplexing(tmp_path):
    with FixtureServer(tmp_path/"sock", "out_of_order") as server:
        with Client(server.path) as client:
            model = client.load(PROFILE)
            with concurrent.futures.ThreadPoolExecutor() as pool:
                future = pool.submit(model.embed, ["private input"])
                assert server.started_embed.wait(1)
                assert client.get_status()["ready"]
                assert future.result(1).vectors == [[1.0, 0.0]]


def test_python_retry_preserves_exact_request_and_deadline(tmp_path):
    with FixtureServer(tmp_path/"sock", "retry") as server:
        with Client(server.path) as client:
            with client.load(PROFILE) as model:
                start = time.monotonic()
                assert model.embed(["private input"], timeout_ms=500).dimension == 2
                assert time.monotonic() - start < .5
        embeds = [r for r in server.requests if r["method"] == "embed"]
        assert len(embeds) == 2 and embeds[0]["params"] == embeds[1]["params"]
        assert embeds[1]["timeout_ms"] < embeds[0]["timeout_ms"]


def test_python_total_deadline(tmp_path):
    with FixtureServer(tmp_path/"sock", "timeout") as server:
        with Client(server.path) as client:
            model = client.load(PROFILE)
            start = time.monotonic()
            with pytest.raises(InferenceError, match="DEADLINE_EXCEEDED"):
                model.embed(["private input"], timeout_ms=80)
            assert time.monotonic()-start < .3


@pytest.mark.parametrize("payload", [b'{"x":1,"x":2}', b'{"x":NaN}', b'{"x":1e999}', b'{"x":"\xff"}'])
def test_decoder_is_strict(payload):
    with pytest.raises(InferenceError, match="PROTOCOL_ERROR"):
        _decode(payload)


def test_c_parser_under_address_and_undefined_behavior_sanitizers(tmp_path):
    target = tmp_path / "parser-stress"
    subprocess.run(["cc", "-std=c11", "-g", "-O1", "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                    str(ROOT/"tests/client_parser_stress.c"), "-lpthread", "-lm", "-o", str(target)],
                   check=True, capture_output=True)
    subprocess.run([str(target)], check=True, capture_output=True, timeout=30)


def test_local_acquire_timeout_disconnects_to_revoke_unreturned_lease(tmp_path):
    with FixtureServer(tmp_path/"sock", "late_acquire") as server:
        with Client(server.path) as client:
            start = time.monotonic()
            with pytest.raises(InferenceError) as timed_out:
                client.load(PROFILE, timeout_ms=50)
            assert timed_out.value.code == "DEADLINE_EXCEEDED"
            assert time.monotonic()-start < .12
            with pytest.raises(InferenceError, match="CONNECTION_LOST"):
                client.get_status()
            assert server.disconnected.wait(.5)
            assert server.active_leases == 0

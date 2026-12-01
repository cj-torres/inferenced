# C SDK, ABI 1

`make -C c` builds `libsystem_inference.so`, its ABI soname link, and the executable `c/example`. No third-party JSON library is required. The parser and encoder are original project code. Linux/POSIX sockets, pthreads, and libm are the only C dependencies. The build uses warnings as errors, stack protection, immediate binding, and RELRO.

```sh
c/example EXACT_PROFILE_ID 'How are file changes approved?' /run/system-inference/inference.sock
```

The header documents every exported function and ownership rule. Embeddings are contiguous IEEE-754 float32 values in row-major order. A result also includes exact semantic profile, bundle, execution, purpose, normalization and server identity. `receipt_json` retains the validated complete response, including registry revision, token/truncation counts and durations. Free results using `si_result_free`; release leases before freeing a model. Disconnect releases every lease associated with the connection on the server.

Input lengths are UTF-8 byte counts. Invalid UTF-8 and embedded NUL are rejected. Socket paths and identity arguments are NUL-terminated strings. The API never takes model paths, provider options, URLs or executable adapters.

Calls on one client are serialized. Different model objects can share that client; one model object must not be used by simultaneous calls. `si_cancel` can run in another thread while an RPC is waiting and sends cancellation for that connection's active request. Its success means the request was sent; the active operation's response decides whether cancellation completed. It does not claim that device resources have been reclaimed. Disconnect and frees must run after other callers have joined.

Each operation has one monotonic deadline, including lock wait, framing, replies, and backoff. Up to two retries occur only for errors the server explicitly marks retryable; each retry preserves the same profile, purpose and texts and reduces the server timeout. Connection loss is returned to the caller. There is no automatic reconnect or reuse of stale leases. The application must reconnect and acquire a new lease before recomputation.

The client rejects incompatible protocol versions, malformed/duplicate JSON keys, nonfinite numbers, oversize frames, identity changes, and mismatched vector receipts. It independently checks row count, dimension, float32 range, the profile's normalization tolerance, per-item token/truncation counts, and aggregate token limits before making any result available. No vectors are returned on partial failure.

Run the shared Python/C adversarial fixtures with `python -m pytest -q tests/test_client.py`. The fixtures cover fragmented framing, strict JSON, version mismatch, connection loss, stale instance, cardinality, receipt substitution, norm/float validity, token counts, cancellation and retries. Live daemon evidence is recorded separately from these deterministic protocol tests.

## General ONNX tensors and hardware constraints (0.2)

`si_acquire` accepts an authorized readable model name or exact profile ID. `si_acquire_ex` additionally accepts a required device kind and the CPU graph-fallback rule. `si_run` accepts a bounded array of `si_tensor` inputs and returns `si_tensor_result`; call `si_tensor_result_free` after use. `si_model_free` still does not replace releasing a live lease.

```sh
cc -std=c11 -I c examples/run.c c/system_inference.c -pthread -lm -o /tmp/inference-run
/tmp/inference-run "${XDG_RUNTIME_DIR}/inferenced-0.4/inference.sock" cpu
```

This executes the authorized `affine-demo` graph on CPU and checks the expected output. Use `gpu` with a separately qualified CUDA execution. The header documents dtype, rank, count and caller-buffer ownership. Generic results retain validated immutable identities and tensor schemas.

# Protocol 2 method contract

Normative companion to [the 0.3 specification](README.md). These methods are design targets, not implemented endpoints. Peer UID is obtained from the Unix transport; requests never supply an authoritative UID.

## Envelopes and negotiation

Start with a protocol-1 `hello`, for example:

```json
{"version":1,"request_id":"hello-1","method":"hello","timeout_ms":3000,"params":{"versions":[2,1]}}
```

A server selecting 2 responds in the version-1 envelope with `data.protocol_version=2`, its epoch/instance ID and capabilities. The next request and every subsequent envelope use version 2. A server selecting 1 preserves existing behavior. Only one negotiation is permitted per connection, and application work before negotiation is rejected. A legacy client's `[1]` offer never receives a version-2 payload.

V2 request fields are exactly `version`, `request_id`, `method`, `timeout_ms`, `params`. Request IDs follow the existing bounded ASCII rule and cannot be reused while outstanding. V2 response fields are `version`, `request_id`, `ok`, `server_instance_id`, `catalogue_generation`, and exactly one of `data` or `error`. Error fields are `code`, `stage`, `message`, `retryable`, optional `required_fields` and optional owned `job_id`; details remain bounded and cannot leak unowned model/input information.

The envelope timeout controls that RPC only (1–30000 ms). `infer.submit.params.request.timeout_ms` controls the inference job (1–600000 ms). The CLI's overall `--timeout` also covers its upload/submit/wait work; it passes only its remaining execution budget to submission. A timed-out wait does not cancel an already accepted job. Retry mutations only with their original idempotency key or by first inspecting the returned handle.

Lengths remain four-byte big-endian; requests max 256 KiB and responses max 4 MiB. Strict JSON, finite numbers, no duplicate keys, bounded nesting (16 for protocol envelopes) and exact method fields remain mandatory. JSON Schema character lengths are not UTF-8 byte limits; enforce both where specified.

## Public inference endpoint

`model` is an authorized readable name or immutable ID. A pin or explicit immutable ID bypasses mutable name resolution only within the caller's existing authority. Opaque input, pin and job IDs are at least 128-bit random tokens with a type prefix and server-epoch association. Responses never grant authority by possession alone.

| Method | Parameters | Successful data |
|---|---|---|
| `models.list` | optional cursor, limit 1–100 | Authorized model summaries, opaque next cursor, catalogue generation. |
| `models.describe` | model, optional resolved boolean | Task/input/output schemas, options/defaults/origins, support/device/format limits; no credentials or private internal paths. |
| `formats.list` | none | Installed decoder build and certified container/codec capabilities; distinguishes decodable formats from selected-model compatibility. |
| `input.begin` | encoded_bytes 1–67108864, media_type_hint, idempotency_key | upload_id/blob_id, offset 0, reserved bytes, expiry. The type remains untrusted until probing. |
| `input.chunk` | blob_id, offset, data_base64 | next offset and expiry. Decoded chunk size 1–131072 bytes; strict base64 with no extraneous data. |
| `input.commit` | blob_id, encoded_bytes, optional sha256 | Immutable readable blob descriptor after verified size/digest; not a claim that decoding succeeded. |
| `input.describe` | blob_id | Owned handle state, bytes, available probed metadata and expiry. |
| `input.release` | blob_id | Released caller reference; reports whether active jobs retain the blob. Repeated release is harmless within the current epoch. |
| `residency.acquire` | model, schedule, ttl_seconds 60–86400, idempotency_key | Pin/load job ID. Actual READY pin and placement obtained through job.wait/result. Admission failures create no pin. |
| `residency.list` | optional model | Caller pins with status, model/execution IDs and expiry. |
| `residency.renew` | pin_id, ttl_seconds | New expiry within capability bounds. Does not reselect hardware. |
| `residency.release` | pin_id | Pin reference released; remaining-worker-use indicator. Idempotent within epoch. |
| `infer.submit` | request matching natural-request schema, idempotency_key | job_id, resolved model_id, admitted/queued state, deadline and support profile. |
| `job.get` | job_id | Kind, phase, progress where measurable, expiry/deadline and terminal state. |
| `job.wait` | job_id, after_revision, wait_ms 0–30000 | Changed snapshot or timeout snapshot with revision. The envelope timeout must exceed requested wait by a bounded transport margin, or wait_ms must be reduced. |
| `job.result` | job_id | Complete typed result and receipt, or terminal error. Before completion returns nonterminal state; never partial embeddings. |
| `job.cancel` | job_id | cancellation_requested flag and observed current state; cannot promise native reclamation before it is observed. |
| `job.release` | job_id | Releases retained terminal results; active-job release does not implicitly cancel. |
| `status` | optional own model/job/pin filter | Safe service/capability, caller quota, containment and resource information. |

For `job.wait`, max effective wait is min(requested wait, envelope timeout minus 250 ms); reject envelope timeouts below 251 ms when a nonzero wait is requested. This avoids setting equal transport and server wait deadlines. Poll revisions instead of returning repeated logs. Do not invent a percent-complete estimate where the phase has no reliable denominator.

Asynchronous acquisition solves the difference between a short control RPC and a potentially slow cold load. Its successful terminal result contains pin_id, model_id, execution_id, READY time, expiry and actual placement. Expiry is measured from READY. Cancellation during load releases the pending reservation and never leaves an acknowledged live pin. Inference submissions using a still-loading pin fail with a retryable not-ready state; callers wait for acquisition first.

Idempotency keys are 16–96 bounded ASCII characters. The server binds each to caller UID, method and canonical mutation arguments; a changed payload under the same key fails. Pending and recently completed public mutations retain deduplication records for 30 minutes, within caller quotas; a stale key beyond that window must not be assumed to deduplicate. Key retries count against normal connection/byte limits but do not duplicate admitted work. Catalogue registration deduplication uses its durable job journal instead.

Only complete results within negotiated limits may use `job.result`. Natural tasks in the initial profiles must fit a single 4 MiB result; declared model output bounds and serialization bounds are checked before admission where possible. A runtime violation returns an explicit output-limit error and no usable success. Result retention limits are additional aggregate bounds. Paging is limited to listings/progress in this initial protocol; generated content streaming/paged tensor output is not implied.

The existing connection-owned lease/embedding/tensor methods remain available under protocol 1, preserving their schemas. Implementations may expose additive v2 lease methods later, but the initial v2 natural-input API uses jobs and optional pins. Both SDKs retain the legacy tensor path.

## Operator control endpoint

This endpoint uses the same framing/negotiation but its own authenticated capability checks. The inference endpoint must reject these method names rather than forward them.

| Method | Parameters | Successful data |
|---|---|---|
| `registration.submit` | authoring recipe, idempotency_key, optional noninteractive | Durable registration job ID and initial resolved/needs-input state. |
| `registration.get` / `registration.wait` | job_id; wait additionally after_revision and bounded wait_ms | Safe progress, pinned source, required fields and outcomes. |
| `registration.resume` | job_id, validated field overrides, idempotency_key | Resumed job revision or precise unresolved prerequisite. Cannot change pinned source implicitly. |
| `registration.cancel` | job_id | Stage-aware cancellation state; commit already acknowledged as successful cannot be retroactively treated as cancelled. |
| `registration.result` | job_id | Registered model/execution IDs, name, caller-access result, certificate summary and catalogue generation, or an actionable terminal state. |
| `models.update.prepare` | name, source revision, optional overlay, idempotency_key | Validated replacement job/proposal; existing name unchanged. |
| `models.update.activate` | proposal_id, expected_catalogue_generation, idempotency_key | Atomic retarget result; existing pins/leases/vector bindings unchanged. |
| `models.revoke` | immutable model_id or execution_id, expected generation, reason | Audited revocation generation; no new requests/results after application of revocation, preserving unaffected variants. |

`add`, `update` and custom recipes belong here; loading/inference cannot manufacture operator authority. Updating a package or a current-user grant never changes unrelated user policies. A system registration needs-input result for gated HF access names the access prerequisite without exposing a token. Credentials are supplied through the caller's configured HF credential mechanism and narrowly handed to acquisition, not embedded in recipes, IPC progress or command history.

## Semantic validators beyond JSON Schema

The companion schemas intentionally fix authoring and request syntax, not a universal model schema. The implementation must additionally enforce:

- Supported recipe/processor/procedure IDs, permitted component substitution, HF source/revision policy and canonical relative graph paths (no traversal, absolute paths, backslashes or symlink escapes).
- UTF-8 and aggregate byte/depth limits; valid finite values; no unknown recipe overrides.
- Task/modality/cardinality combinations, valid transcription input (one audio part or one explicitly audio-selected video), generation template roles and message ordering.
- Time-range end greater than start, bounds within actual duration, valid track selectors and supported stream types. `audio_track` is invalid for a visual-only video part.
- Source/decode shapes, budgets, model-specific option bounds and unsupported precision/device combinations.
- Owned committed blobs/pins, immutable name resolution, limits at admission and revocation before dispatch/result delivery.
- Output cardinality/schema, finite values, semantics and receipt integrity before results reach the caller.

Local path examples are CLI-only. Their media paths resolve relative to the JSON request file's parent; stdin requests resolve relative to the caller's current directory. The CLI opens regular readable files with bounded reads and uploads their actual bytes. The daemon's wire schema rejects `path` fields even if the daemon happens to have filesystem permission. An opened source changing during upload produces an explicit changed-input failure or a verified snapshot, never a silently mixed file.

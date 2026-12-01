# Package preparation API v1

Normative companion to [Inferenced 0.4](README.md). These are proposed endpoints. Existing natural inference stays on protocol 2 with the [0.3 framing, envelopes and public methods](../0.3/ipc.md). New control methods require negotiated capability `package_preparation_v1`. Missing capability returns `UNSUPPORTED_CAPABILITY`; neither client silently falls back to a network-enabled registration endpoint.

All methods below belong to the separately authorized local control socket, except existing `models.describe`, `formats.list` and `status`. When the capability is negotiated, `status` includes a safe `preparation` summary with default target classes, caller-visible limits, worker availability and active owned preparation counts; raw paths/credentials and other callers' jobs are excluded. Peer UID is authoritative. Public inference sockets reject these method names. Bound argument objects reject unknown fields. Mutation keys are 16–96 bounded ASCII characters and bind UID, method and canonical arguments. Creation/result replay records persist for the lifetime of the durable object and at least 7 days after terminal release. Recognized expired keys return `IDEMPOTENCY_EXPIRED`. After the advertised retention window, deduplication is not guaranteed: clients must reconcile package/catalogue state and must not automatically replay an old mutation as new work. Retention metadata is bounded by per-UID quotas; reject new work if preserving required records would exceed the quota.

Requests remain <= 256 KiB and replies <= 4 MiB. A mutation returns a handle before long work. Waits use revisions and the existing 30-second RPC bound. Control-response paging uses opaque UID-bound cursors, limit 1–100; an oversize individual object produces `OUTPUT_LIMIT`, not truncated JSON. Input file hashes may appear in owned source/package descriptions because they identify model artifacts; inference input hashes remain private as before.

## Sources and assets

| Method | Parameters | Successful data |
|---|---|---|
| `sources.create` | source descriptors, idempotency_key | source_set_id, OPEN state, inventory limits, expiry |
| `sources.inventory.append` | source_set_id, sequence, entries (1–128), idempotency_key | accepted sequence, total entries, rolling inventory digest |
| `sources.inventory.seal` | source_set_id, inventory_digest, idempotency_key | SEALED source_set_id and immutable inventory digest |
| `sources.get` | source_set_id, optional cursor/limit | Source state, owned inventory/asset descriptors, authoritative upload offsets, expiry; paged |
| `sources.release` | source_set_id, idempotency_key | Caller reference released, retained_by_jobs/packages indicator |
| `assets.begin` | source_set_id, file_id, idempotency_key | upload_id, authoritative offset, declared size, reserved bytes, expiry |
| `assets.chunk` | upload_id, offset, data_base64 | durable next offset and expiry |
| `assets.commit` | upload_id, encoded_bytes, sha256, idempotency_key | asset_id, daemon-computed digest/size, VERIFIED state |
| `assets.abort` | upload_id, idempotency_key | Aborted upload, observed disk reclamation state |

Provider identity is provenance only. Each origin contains `provider`, `reference`, `revision`, and optional `requested_revision`; all are bounded strings and provider is an open namespace. The daemon does not maintain a provider enum, validate HF commit syntax, resolve revisions, authenticate to a provider, or treat reference strings as fetchable addresses. The importer guarantees its own upstream pinning convention (hf-infget uses a concrete HF commit); daemon-computed file hashes and frozen snapshots establish byte immutability independently of that claim. Unknown well-formed providers must be accepted under the same source-agnostic local package policy. Installation allowlists may restrict permitted providers explicitly, but no implementation change is needed to recognize another namespace.

Source descriptor and inventory syntax is defined in [source-inventory.schema.json](schemas/source-inventory.schema.json). A complete inventory document is a portable representation, not a single large RPC payload. Create sends its descriptors; append sends its files in bounded pages. Inventory digest is SHA-256 of versioned canonical strict JSON containing descriptors and files sorted by `(source_key, path)`; arrival order does not affect identity. Reject duplicate paths, IDs and conflicting revisions before seal. Names are UTF-8 relative POSIX paths with no absolute paths, empty/dot/dot-dot segments, backslashes, NUL or normalization collisions.

Source state is `OPEN -> SEALED -> RELEASED/EXPIRED`. Seal freezes the inventory, not staged availability. Files become available only through committed assets. A file ID refers to exactly one source_key/path/size/upstream-digest tuple in that sealed inventory. Changes require a new source set. Empty inventories fail seal. Total count/UTF-8 byte limits apply across pages, not merely per request; inventory metadata is capped at 16 MiB per source set.

An asset transfer is UID-owned and durable. Only regular byte objects are accepted: no directory creation requests, links, device nodes, extraction commands or archives implicitly unpacked from source files. ONNX external-data references must resolve solely to verified package assets; validate ranges and path safety during assembly.

Chunks contain 1–131072 decoded bytes and strict base64. Sequential offsets are required. Retry of the immediately preceding acknowledged chunk succeeds only with matching bytes; gaps/conflicts fail. After a lost response, `sources.get` returns the authoritative offset; the client resumes there. A zero-byte inventory entry requires no chunks and commits with SHA-256 of the empty byte string. At commit, exact length and the client's final SHA-256 must match the daemon's independent digest. Supported upstream digest claims must also match. Commit is idempotent and changes the file's staged reference atomically. Deduplicated storage still requires authorized verified byte submission; possession of a digest is not access.

`assets.begin` is admitted against the declared file size and shared staging quota. Partial writes never become plan-readable. Expired/released sources with no active references are garbage-collectable. Running jobs retain their exact immutable input snapshots; releasing the caller's reference does not delete those bytes. A durable package contains or retains all assets needed for offline use and supported revalidation. Source-only reference weights may use a documented retention policy; if removed, revalidation returns `NEEDS_ASSETS` rather than pretending to rerun its reference.

## Planning and preparation

| Method | Parameters | Successful data |
|---|---|---|
| `recipes.list` | optional cursor/limit | Installed recipe IDs, versions, task families and supported customization summaries |
| `recipes.describe` | recipe_id | Bounded typed settings/component schema, origins and declared identity effects |
| `packages.plan` | request (preparation request), idempotency_key | preparation job_id of kind PLAN |
| `packages.prepare` | ready plan_id, idempotency_key | preparation job_id of kind BUILD |
| `packages.import` | source_set_id, manifest_file_id, targets, require_all_targets, timeout_ms, idempotency_key | preparation job_id of kind IMPORT; consumes supplied model.json and payloads |
| `packages.describe` | prepared_id or package_id (exactly one), optional cursor/limit | Owned immutable package summary, dependency/certificate status, evidence references |
| `packages.revalidate` | model_id or prepared_id (exactly one), targets, require_all_targets, idempotency_key | preparation job_id of kind REVALIDATE |
| `packages.release` | prepared_id, idempotency_key | Caller prepared-package reference released; committed catalogue/pin/job references retained |
| `preparation.get` | job_id | Kind, state, phase, revision, deadline, measured progress, resource status |
| `preparation.wait` | job_id, after_revision, wait_ms | Changed or timed-out snapshot |
| `preparation.result` | job_id | Complete result or terminal error; pending state if unfinished |
| `preparation.resume` | job_id, idempotency_key | Resumed job with validated reusable artifacts; deadline and new revision |
| `preparation.cancel` | job_id, idempotency_key | Cancellation requested and observed phase/reclamation state |
| `preparation.release` | terminal job_id, idempotency_key | Journal/result retention reference released subject to deduplication/audit retention |

[Preparation request](schemas/preparation-request.schema.json) contains only source_set_id, optional task/recipe_id, typed override values, pinned asset component selections, requested target classes, require_all_targets and preparation timeout. It cannot contain names to publish, credentials, URLs to fetch or commands. Per-recipe semantic validation follows syntax validation. Name defaults are supplied only at registration.

PLAN work is performed in a bounded offline worker. A successful plan-job result has one of these statuses:

- `NEEDS_ASSETS`: plan_id, plan_revision, required entries `{file_id, source_key, path, encoded_bytes, roles}`, the staged availability revision and next-step text. Each entry must match the sealed source inventory. This is a completed planning result, not a failing transfer or an unsupported model.
- `NEEDS_INPUT`: plan_id/revision, required field names with bounded JSON field schemas, reasons and allowed values. Secrets are never requested through these fields.
- `READY`: immutable plan_id, consumed source snapshot digest, resolved task/recipe/settings/origins, graph/processor roles, exact asset digests, target outcomes/constraints, required dependencies and estimated resource budgets.

`packages.plan` binds the source availability revision when accepted. Same-key retries reproduce that exact job; after new assets or settings, submit a new key. The result identifies the snapshot it examined. READY plans remain immutable regardless of later source uploads. A changed READY plan or changed source selection creates a new plan ID. `preparation.resume` cannot mutate a plan or its source; changed semantic input goes through planning again. Resume preserves the original absolute deadline. After expiry, deliberate resubmission of the same immutable plan with a new operation key creates a new bounded job and may reuse validated artifacts; clients cannot renew deadlines through automatic retries.

BUILD/IMPORT result is PREPARED with opaque prepared_id, immutable package_id, model/artifact/vector-space IDs as applicable, execution IDs and per-target certificate outcomes, effective limits, storage/retention summary and evidence references. Per-target failures are explicit. Unsupported export/adapter outcomes preserve diagnostic evidence and reusable verified inputs. No success means merely “model file parsed.”

REVALIDATE uses stored local artifacts and available source references, generates fresh evidence for relevant dependency changes, and atomically updates affected execution records of an already registered model under existing publication authority. It does not change names/defaults, grant new users access, fetch a missing source, or claim an old semantic ID for changed semantics. For an unregistered package it returns a new PREPARED record and prepared_id; the immutable package_id remains unchanged unless the portable manifest itself changes. If semantic differences are discovered, return `SEMANTIC_CHANGE` requiring new preparation/registration.

Preparation jobs survive client disconnect. On daemon restart, active native work becomes INTERRUPTED after owned worker cleanup; automatic restart does not replay it. `resume` rechecks resources, authorization, sealed input/plan identity and reusable output derivations. Cancellation during a final atomic evidence publication must resolve to the actual committed outcome; no contradictory cancelled-success receipt.

`packages.import` is the direct, provider-independent bundle path. manifest_file_id must identify a verified staged model.json of at most 4 MiB. All its payload paths/digests must match verified files in the sealed source set; extra transfer-only inventory metadata is not copied into the sealed package. The client uses the local directory root as the path base, and the daemon only sees inventory/asset IDs. Import resolves installed recipe/processor/procedure IDs, validates the hand-authored manifest and performs required local execution checks without downloading or re-exporting an already suitable graph. It returns the same PREPARED record as BUILD. Source size/transfer and preparation resource limits apply. See [the JSON storage contract](storage.md) for computed IDs and directory sealing.

An opaque prepared_id uses the existing pkg_ handle syntax, is UID-owned and persists with its durable prepared record. package_id is now reserved for the immutable `sha256:...` manifest identity and is not an authorization token. `packages.describe` checks authority even when addressed by a known digest. A deleted/expired prepared handle cannot be revived by knowing its package digest.

## Registration and proposals

| Method | Parameters | Successful data |
|---|---|---|
| `registration.commit` | prepared_id, name, name_defaults, expected_name_binding (null or exact binding object), idempotency_key | REGISTERED receipt: IDs, generation, name/defaults, caller_access, runnable targets |
| `registration.get` | idempotency_key | NOT_FOUND, COMMITTING, REGISTERED or terminal error with the durable mutation outcome |
| `models.update.prepare` | name, prepared_id, expected_name_binding, name_defaults, idempotency_key | Frozen proposal_id, old/new model IDs, semantic/default differences and observed generation |
| `models.update.activate` | proposal_id, expected_catalogue_generation, idempotency_key | Atomic activation receipt |

`expected_name_binding` is null for creation, or an exact object `{model_id, package_id, defaults}` obtained from the current binding for replacement. Comparing only model_id is insufficient when a package or defaults changed under the same semantic model. The publisher compares the entire binding atomically. `models.describe` reports this authorized binding when called by name.

`registration.commit` is a short, recoverable publication operation. It cannot perform downloads, source inspection, export or arbitrary long inference tests. If relevant execution evidence is stale, it returns `REVALIDATION_REQUIRED` and a package reference; the client invokes revalidation first. Publication may use a background journal internally but must expose COMMITTING through `registration.get` when a transport timeout leaves the outcome unknown.

`registration.get` queries only the caller's registration.commit operation key. Unknown/expired keys do not grant package access. A published same-name/same-model/same-package/same-default tuple is a successful no-op only if the caller already has the necessary authority and access; otherwise apply the configured atomic grant policy or deny. Changed arguments under one key always fail. Name conflict checking is performed atomically with publication.

`models.update.prepare` in this capability replaces the 0.3 source-revision-taking variant; it accepts a prepared local package through prepared_id. Old control clients must negotiate their capability or receive `UNSUPPORTED_CAPABILITY`, never silently reinterpret the shape. Public protocol-1 and natural-input protocol-2 methods are unaffected.

## Errors and endpoint separation

Inherit 0.3 errors and add `UNSUPPORTED_CAPABILITY`, `SOURCE_CHANGED`, `MISSING_ASSET`, `INTEGRITY_MISMATCH`, `PLAN_STALLED`, `NEEDS_ASSETS`, `NEEDS_AUTHORIZATION`, `REVALIDATION_REQUIRED`, `SEMANTIC_CHANGE`, `INTERRUPTED`, `IDEMPOTENCY_EXPIRED` and `OUTPUT_LIMIT`. Errors state stage, retryability, precise missing requirement and an owned handle where applicable. Do not disguise runtime invalidation as absent hardware.

HF download/auth/network errors originate in hf-infget with stage `DOWNLOAD` or `RESOLVE_HF`. The importer renders these alongside daemon errors but preserves origin and job IDs. Daemon errors never include signed URLs or tokens. A daemon recipe may recognize a known HF family from untrusted metadata, but cannot instruct the importer to contact an arbitrary host, add an unrequested repo, execute code or transmit user inference data.

## Local file transfer and job retention

Linux operator clients can negotiate `asset_fd_v1` after reserving an inventory entry with `assets.begin`. The client listens on a random abstract AF_UNIX address matching `inferenced.asset.[0-9a-f]{48}`. It calls `assets.offer` with the address, upload ID and a fresh idempotency key, then verifies the connecting peer against the control socket's credentials before sending the byte `F` and one read-only regular-file descriptor using SCM_RIGHTS. The daemon authenticates the peer UID, checks the pinned size, copies from that descriptor into its existing reservation, and checks the upstream SHA-256 when present. `assets.wait`, `assets.result` and `assets.cancel` operate on the returned transient job ID. After reconnecting, the client can inspect durable verification state with `sources.get`.

A filtered `residency.list` includes worker state, placement, and outstanding memory reclamation for the selected natural model. Releasing a pin permits eviction after the configured idle period.

Use `preparation.release` to free the result slot of a completed plan or build. Registered packages, prepared package handles and source inventories have separate lifetimes. The daemon holds at most 64 unreleased preparation results per UID. Explicitly released job identities remain available for at least seven days for replay and audit. The daemon admits up to 1,024 retained identities per UID, including released records, during that window.


## Input overloads

The protocol-2 hello capability `input_overloads_v1` adds `models.describe.input_overloads` and input-based dispatch on `infer.submit`. Both `infer.submit` and `tensor.submit` accept a tensor request with `model`, `input`, and optional `network`, `task` (tensor), `schema_version` (1), `timeout_ms`, and `schedule`. Native packages also support `pin_id`. The inference job result includes `task`, `outputs`, and a placement receipt. A native graph result includes the selected `network`. The serving certificate binds the discovered tensor signature to its sealed artifact. [Input examples, selection and transport bounds](../../docs/input-recipes.md)

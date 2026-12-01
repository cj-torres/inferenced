# System Inference 0.3: callable model packages

Implementation specification · 9 September 2026 · design complete, implementation pending.

This specification incorporates the user's requirements for Hugging Face-only acquisition, straightforward terminal use, automatic processor/network assembly, customization, and natural text/image/audio/video input. MUST requirements are acceptance gates. Numeric defaults below are proposed engineering limits to implement and verify, not measured capabilities of release 0.2. Capability certificates may narrow them; installation policy may lower them. Raising them requires corresponding resource and acceptance evidence.

Companions: [exact IPC methods](ipc.md), [recipe schema](schemas/model-recipe.schema.json), [daemon request schema](schemas/natural-request.schema.json), [CLI-local request schema](schemas/local-request.schema.json), [examples](examples/README.md), and [schema/example validation](validation.json).

The running 0.2 broker remains the implementation baseline. Its CPU/GPU execution, legacy embeddings, UID authorization and isolation must be preserved. This document supersedes the earlier multimodal addendum as the implementation contract. It does not authorize unrelated changes to host services, model sources or database contents.

## 1. Outcome and scope

A user can register a supported Hugging Face checkpoint under a readable name, give the daemon ordinary text or media files, and obtain meaningful task results. The daemon owns preprocessing, ONNX execution and postprocessing. Applications need no model-specific tokenizer, tensor construction or media-processing code.

Required task patterns are text and multimodal embeddings, image/text scoring, speech recognition, and text/image/video-conditioned text generation. Required input modalities are text, image, audio and video, including model-supported combinations. Outputs are embeddings, scores, text and task-supported timestamps. Native audio/image/video generation, training, arbitrary remote model execution and document extraction from PDF/DOCX are separate task extensions. A generic tensor API remains available to advanced applications and cannot bypass a registered natural-input task's contract.

Hugging Face is the sole model acquisition service. Model and processor components may come from different explicitly pinned HF repositories if a supported recipe permits the combination. No GitHub-release, arbitrary URL or other model-hub downloader is required. Software packages/codecs remain ordinary installation dependencies. Previously registered offline bundles can be restored with their original HF provenance.

The initial physical targets remain this host's CPU and RTX 3090. The provider interface and selection rules retain NPU support, but no NPU execution is advertised until tested on actual hardware. Inference stays local and offline. Registration may access HF through a separate acquisition process.

## 2. Vocabulary and identities

| Object | Definition |
|---|---|
| Network | One ONNX graph and its external weights, with bounded tensor signatures. A package can contain multiple networks. |
| Processor | Trusted installed implementation plus pinned assets/configuration for input or output transformation. A tokenizer is a component of a processor. |
| Common decoder | Shared file/container decoding into typed content; it does not select model-specific semantic transforms. |
| Recipe | Declarative rules that assemble components, choose a supported execution procedure and resolve user options. |
| Model package | Callable task contract + input processor + reference network(s) + execution procedure + output processor. |
| Execution variant | A certified implementation of that model package using concrete networks, precision, runtime, provider and device settings. |
| Name | User-facing reference to an immutable model revision; applications ordinarily use this. |
| Residency pin | Expiring daemon-owned request to keep one execution available after a CLI process exits. Distinct from a request lease. |

Content-addressed network, processor and package artifacts are deduplicated. The internal IDs have separate purposes:

- `model_id`: digest of the resolved semantic package contract, reference component identities and semantic settings. Names, timestamps, installation paths and hardware preferences are excluded.
- `artifact_id`: digest of an immutable file manifest. Changes whenever packaged bytes change.
- `execution_id`: digest binding model compatibility, concrete executable artifacts, processor/decoder implementation builds, runtime/native libraries, provider/device and precision/options.
- `vector_space_id`: embedding-only semantic contract identifier covering tokenizer/feature processing, modality/task prompts, normalization, pooling, dimensions and all embedding-affecting rules. A model with unrelated outputs does not use this field.

Derived ONNX exports or alternate precisions may implement the same semantic package/vector space only through an explicit compatibility certificate. An unproven change creates a new identity. Names are never sufficient to validate stored vectors.

For unchanged legacy text profiles, preserve their current `profile_id` as `vector_space_id` and verify the exact legacy contract. A new wrapper package ID must not force an unnecessary DB migration when the existing vector semantics are demonstrably unchanged. Modified prompts, pooling, image transforms, resampling or dimensionality do require a new vector-space identity.

Canonical serialization must use a versioned domain and sorted, strict JSON as in the current registry, with bounded finite values and artifact digests. No executable expressions, YAML tags or implicit filesystem resolution participate in identity. Input content hashes stay private; they must not enter ordinary logs or public identity receipts.

## 3. User experience

The installed executable is `inference`, on PATH. These are the required commands for 0.3, not commands supported by 0.2:

```sh
inference add Qwen/Qwen3-Embedding-0.6B --name search
inference models
inference inspect search
inference inspect search --resolved
inference load search --device auto --ttl 30m
inference embed search --text "Find technical documentation about model execution."
inference unload search

inference add Qwen/Qwen3-VL-Embedding-2B --name visual-search
inference embed visual-search --image photograph.jpg
inference embed visual-search --text "A diagram" --image diagram.png
inference embed visual-search --video clip.mp4

inference add openai/whisper-large-v3-turbo --name speech
inference transcribe speech --audio recording.mp3
inference generate vision-chat --text "Describe the scene." --image photograph.jpg
inference infer visual-search --input request.json --json
```

The last generation example assumes `vision-chat` was separately registered to a compatible generation package. Specialized commands are thin argument parsers over the same daemon inference method; they must not implement preprocessing or invoke an in-process model.

- `add` follows progress to usable registration by default; `--detach` returns a job ID. `add --recipe file.json` applies a declarative recipe/overlay. `--revision` pins a requested HF revision. Repeating an identical successful add is idempotent; a different package under an existing name reports a conflict.
- `models` lists only authorized models, their tasks, support state and loaded/pinned state. `inspect --resolved` reports components, effective settings, their source and allowed overrides. `formats` reports actually installed/tested decoders and codec combinations.
- `infer` accepts the common typed-input schema. `embed`, `score`, `transcribe` and `generate` build that same schema. Supported modality combinations are taken from the model contract. Repeated `--image` flags and text/media ordering are represented explicitly; ambiguous mixed input should use a request file.
- `--text-file` reads UTF-8 text; `--input` reads structured JSON. `--input -` reads JSON from stdin. `--jsonl` submits bounded records independently and emits one identified result/error per record; it is not a single atomic batch. A model's ordinary embedding batch remains all-or-nothing as in 0.2.
- `load` returns an expiring pin and actual placement. `unload` releases the caller's pin(s), not other clients' leases, and reports if an execution remains in use. `--pin PIN` makes inference use that exact execution; otherwise normal model inference considers residency during automatic selection and need not choose a particular pin.
- `update NAME --revision REF --preview` resolves and validates a proposed replacement without retargeting the name. `--activate` atomically retargets after successful validation and existing authority checks. Existing leases, pins and DB bindings retain their immutable IDs. Changing an external DB binding is never implicit.
- `jobs`, `wait JOB`, `resume JOB --set FIELD=VALUE` and `cancel JOB` support durable registration jobs and bounded inference jobs. Interactive `needs-input` asks only unresolved necessary questions; `--non-interactive` returns the required fields and a resumable job ID.

Socket resolution: explicit `--socket`, then `INFERENCE_SOCKET`, then the current user's registered broker socket, then the system socket. If both user and system endpoints are available without an explicit preference, report both and require a selection instead of connecting unpredictably. Remembering an explicitly chosen default is a client configuration operation.

Progress goes to stderr. `--json` produces one machine-readable terminal result with no progress mixed into stdout. Interactive defaults may render tables/text; redirected stdout defaults to JSON. Errors include a stable code, stage, safe message, retryability and the smallest actionable next step. Exit statuses: 0 success, 2 invocation error, 3 needs input, 4 unsupported/unvalidated capability, 5 denied, 6 resource limit, 7 execution/validation failure, 8 cancelled, 9 service unavailable, 10 deadline exceeded. No CLI prompts occur in noninteractive mode.

## 4. Resolution, recipes and overrides

A recipe selects trusted installed processor/execution-procedure IDs; users cannot supply Python module paths, shell commands or repository entrypoints. Adding a new processor implementation is a reviewed software extension. Most customization should be parameters or compatible component substitutions within an installed recipe.

Resolution precedence is explicit user override, recognized checkpoint/family recipe, then supported structured HF metadata. Metadata fills only fields for which the recipe defines trustworthy interpretation. Hub tags, network class names, filenames and free-text model cards alone must not determine ambiguous pooling, temporal policy, normalization, prompts or generation behavior.

Every resolved field records `value`, `origin` (override/recipe/metadata), semantic classification and validation rule. Conflicting metadata is actionable, not silently ignored. Customization is divided into:

| Kind | Examples | Effect |
|---|---|---|
| Scheduling preference | CPU/GPU requirement, graph fallback, priority within caller allowance | Request/default policy; no semantic identity change. |
| Declared task parameter | Generation seed, temperature, maximum new tokens, supported transcription language | Validated per request and recorded in result; not an arbitrary processor override. |
| Semantic processing setting | Embedding instruction policy, tokenizer, pooling, crop/resample rules, embedding dimensions | Register a distinct resolved model variant and vector-space ID where relevant. |
| Component substitution | Different compatible HF tokenizer/network assets | Re-resolve, validate signatures, generate independent fixtures and recertify. |

Overrides cannot broaden service authority or exceed certified limits. `--set` addresses only fields the selected recipe exposes. Invalid keys return allowed keys/types rather than being silently accepted. The [authoring schema](schemas/model-recipe.schema.json) defines syntax; the selected recipe's generated field schema defines semantics. The authoring schema alone never establishes support.

The resolver writes a complete immutable lock containing HF commit IDs, file digests, recipe and processor versions, execution procedure, resolved semantic settings, input/output schemas, declared budgets and provenance. All moving references disappear from the lock. Updates produce a new lock. The package contains sufficient processor assets to operate offline.

## 5. Registration transaction and authority

Registration job states:

`RESOLVING → DOWNLOADING → PREPARING → VALIDATING → CERTIFYING → COMMITTING → REGISTERED`

`NEEDS_INPUT`, `NEEDS_ADAPTER`, `NEEDS_EXPORT`, `PAUSED_RESOURCE`, `FAILED` and `CANCELLED` are explicit outcomes with stage-specific resume rules. A needs-input job preserves verified downloads. Jobs resume only against the original pinned source; requesting changed source bytes starts a new revision. Unknown task patterns are not executed experimentally in the inference service.

1. Resolve source/recipe, publisher provenance, required assets and access prerequisites. Estimate network, disk, export and runtime resources before committing large downloads.
2. Fetch only the selected assets from pinned HF repositories. Use bounded resumable transfers and integrity checks. Credentials remain with the network acquisition process and are not inherited by exporters/inference workers or persisted in job output.
3. Apply an installed controlled exporter when required, in a separate bounded environment. Record exporter, source and derived hashes. An optional HF-hosted community export must name its distinct publisher and prove correspondence through its own reference tests.
4. Validate signatures and the entire processor/network/output procedure against independent references. Passing `from_pretrained` or ONNX graph loading is insufficient.
5. Certify viable device/precision profiles and measure whole-pipeline resource costs. At least one admitted execution is necessary for a usable registration. Registration status reports unavailable targets explicitly.
6. Stage immutable artifacts, write an audited commit intent, then atomically publish one catalogue generation containing names, model/execution records and the authorized caller grant. Resolve concurrent-name/revision conflicts before commit; acknowledge success only after the broker recognizes the generation and the owner's access.

The public inference socket cannot grant registration privileges. A separate local control endpoint authenticates operators through peer UID and a protected capability policy. In user deployment, the owner can administer that owner's catalogue. Production uses an unprivileged registrar and a narrowly scoped publisher for protected catalogue commits; the publisher neither downloads nor imports model code. Ordinary inference and the registrar cannot write protected policy directly.

Publisher policy can permit `register-and-use-own-model` within installed recipe/source/budget allowances. Such an operation grants the requesting UID access in the same atomic catalogue generation and grants no unrelated UID access. Operators without this capability receive a prepared proposal for the existing administrator flow. Do not report `REGISTERED` when publication succeeded but required caller access did not.

The future v3 catalogue reader must consume one validated snapshot including its grants. Invalid replacement generations preserve the last valid snapshot and expose a reload error. Crash recovery reconciles commit intent with the committed generation. Orphan staging artifacts are reclaimable; active, pinned and externally retained model artifacts are not silently deleted. No registration operation triggers ingestion or rebinds a vector collection.

## 6. Typed natural inputs and task outputs

The common request identifies a model, task, task-specific input, options and scheduling requirements. Text is inline; media uses opaque uploaded blob handles, never a daemon-opened arbitrary path or remote URL. CLI-local request files may contain paths, which the CLI opens and uploads before creating the wire request. The SDK performs the same transport step without model-specific processing.

An input item is an ordered list of typed parts. A part is text, image, audio or video. Mixed parts remain one item; they must not silently become separate independent batch elements. Optional time ranges and track selectors are explicit and bounded. Generation instead uses ordered messages whose content is the same typed-part list.

| Task | Input | Output |
|---|---|---|
| `embedding` | Ordered items plus registered purpose | One finite vector per item, vector-space ID, dimension, distance/normalization contract and transformation accounting. |
| `scoring` | One typed query and ordered candidates | Ordered finite scores with declared direction/meaning; no probability claim unless the recipe defines calibrated/probabilistic semantics. |
| `transcription` | One audio item or explicit audio extraction from a video | Text, supported language metadata, optional timed segments and truncation/chunk accounting. |
| `generation` | Messages containing supported text/media parts | Generated text, token usage, finish reason and any supported structured task fields. |
| `tensor` | Registered bounded tensors | Registered tensor outputs; no bypass of natural-input packages. |

The [natural-request schema](schemas/natural-request.schema.json) fixes syntax. Model-generated schemas constrain allowed modalities/combinations, task options, channels, shapes, durations and limits. All input is validated before scheduling expensive work. Text appearing in an image, document or transcript remains input data, not service instructions.

Initial media scope:

| Modality | Required initial coverage | Rules |
|---|---|---|
| Text | Literal UTF-8; TXT and Markdown; JSON/JSONL task envelopes | Markdown is text unless explicitly processed by a declared adapter. |
| Image | JPEG, PNG, still WebP | Defined EXIF orientation, color conversion, alpha handling and aspect-ratio/crop policy. Animated input needs an explicit supported temporal task or an error. |
| Audio | PCM WAV, FLAC, MP3, Ogg Vorbis/Opus, M4A/AAC | Decode samples with sample rate/channels/timing; recipe chooses channel conversion, resampling and features. No intermediate WAV required. |
| Video | MP4/MOV H.264 with optional AAC; WebM VP9 with optional Opus | Defined frame timestamps/sampling; report codec/container mismatch and unsupported profiles specifically. |

Actual support is a codec/profile/build matrix, not an extension list. The release must test common fixtures for every listed combination. Other codecs return an actionable unsupported error even when the extension looks familiar. PDF/DOCX are not covered by accepting text or images.

Canonical decoded content preserves original dimensions, sample rate, channels, timestamps and selected tracks before model transforms. Pin algorithms that can alter semantics, including orientation/color handling, resampling, feature extraction and temporal sampling. Streaming decoders need bounded buffers and sandbox-level limits even when headers lie about size.

Visual-only models may consume a video's frames; their contract and receipt must state that audio was not used. Audio extraction from video for transcription is explicit. Do not claim joint audio/video understanding by separately transcribing and embedding frames. Timestamp boundaries and frame selection are recorded at the precision needed to reproduce the model input, without logging the media itself.

## 7. Media transport and limits

Initial transport uses bounded chunk uploads over existing framed Unix JSON IPC. This chooses simpler portable Python/C implementation over adding descriptor-passing immediately; sealed FD transfer can be a later negotiated optimization with identical ownership/lifetime semantics.

Methods: `input.begin`, `input.chunk`, `input.commit`, `input.describe`, `input.release`. Begin declares encoded size and media hint, reserves storage, and returns a random UID-owned handle. Chunks carry an exact sequential offset and at most 128 KiB decoded bytes as base64. Identical retry of the last acknowledged chunk is idempotent; gaps, conflicting retries and writes after commit fail. Commit verifies size and integrity before the object becomes readable. User-supplied content digests are for integrity only and are not public deduplication keys.

Handles have at least 128 bits of randomness and are always checked against peer UID. They can be used across that UID's connections, never by token possession alone. Inference acquires a reference before queueing. Explicit release removes the caller reference; active jobs retain access until completion. Unreferenced blobs expire after 10 minutes; partial uploads expire after 60 seconds idle. All handles and pending jobs are invalidated on broker restart; incomplete/private request spools are removed. User media is not a durable cache.

Default ceilings, taking the minimum of service, caller and model limits:

| Resource | Ceiling |
|---|---:|
| Encoded media per blob | 64 MiB |
| Encoded media referenced by one request | 256 MiB |
| Aggregate pending media per UID / service | 256 MiB / 1 GiB |
| Media handles per UID | 16 |
| Decoded image | 32 megapixels, subject to decoded-byte admission |
| Accepted source-audio duration | 10 minutes; longer input rejected or an explicit certified chunk recipe required |
| Accepted source-video duration | 60 seconds |
| Selected visual frames per request | 32 |
| Source streams | At most 2 selected channels and one selected audio track in initial recipes |
| Aggregate decoded/prepared transient memory | 512 MiB per request, within the service RAM budget |
| Text input / batch | 64 KiB per item, 256 KiB aggregate, 32 items; recipe limits can be lower |
| Inference deadline / generated tokens | 10 minutes / 2048 new tokens; certified profiles can be lower |

Frame selection is incremental: the daemon must not decode an entire permitted video into RAM to select 32 frames. Encoded storage, decoded buffers, tensors, staging copies, networks and KV caches each count toward their corresponding disk/RAM/VRAM budgets. Probe decoding runs in a bounded unprivileged worker, not the supervisor. File extensions and metadata alone do not authorize an allocation. A model cannot silently switch to aggressive downsampling to fit a budget; required transformations must come from its declared recipe.

## 8. Processor and execution interfaces

Separate common decoding, model semantics and hardware execution:

```text
CLI / Python / C
       ↓ typed request + UID-owned inputs
Admission and bounded media decoding
       ↓ canonical content with metadata
Registered input processor
       ↓ prepared tensors + shape/resource description
Registered execution procedure → ONNX network sessions on certified hardware
       ↓ model tensors / decoded token steps
Registered output processor
       ↓ typed result + identity/placement/transformation receipt
```

Trusted task adapters implement capability/schema description, source resolution hooks, resource estimation, preprocessing, execution-step construction, postprocessing and independent validation. They receive cancellation/deadline context and immutable input handles. Provider adapters retain session preparation, network execution, graph-placement evidence, cancellation and resource telemetry. Task adapters do not implement device ranking.

Initial installed execution procedures cover single-network encoding, dual encoders, decoder-based embeddings, encoder/decoder generation, and multimodal autoregressive generation. Packages bind named network roles to ONNX graphs and bounded state signatures. This is a small supported procedure catalogue, not an arbitrary user-authored program/DAG interpreter.

Generation must implement prefill/decode phases, cache initialization/growth/ownership, recipe-defined position/mask behavior, EOS/stop handling, maximum generated tokens and detokenization. Speech procedures additionally define feature windows, chunk overlap, language/task controls, timestamp support and output stitching. Cache tensors cannot be shared between unrelated requests. Required networks and processor assets must be admitted as one execution before use.

No silent PyTorch execution fallback is allowed. PyTorch/Transformers may serve as isolated export/reference tools; successful reference execution does not certify ONNX. If a selected candidate cannot be exported with compatible semantics, surface `NEEDS_EXPORT` with the blocking operation and retain the task requirement until a concrete supported solution or explicit scope decision exists.

## 9. Hardware selection, scheduling and cancellation

Preserve explicit required device classes independently of graph CPU-fallback policy. Verified graph participation must cover every network role in a package. For `cpu_graph_fallback=deny`, every participating ONNX graph must meet that rule; ordinary host-side decoding/tokenization is separately disclosed and does not constitute graph fallback.

Choose among certified executions using end-to-end estimated cost: common decoding, model preprocessing, transfer, cold session preparation, queueing, network execution/expected decode steps and postprocessing. Record which terms are measured versus estimated. Shape/workload keys include task, token range, media dimensions/frame counts or audio duration, batch size, precision and hardware/runtime identity. Existing short-text cost estimates cannot be reused as if they measured long media.

The initial policy selects a stable package execution for each lease/job. It does not promise independently optimal placement of every graph or live migration. Prefill and decode scheduling are separate phases; interactive/background fairness and per-UID admission apply throughout. Cooperatively yield between bounded media chunks and no later than eight decode steps or 50 ms of observed decode work between step boundaries. A single native call can exceed the scheduling target; measure and report that behavior instead of promising preemption the backend lacks.

All stages observe one absolute job deadline. Cancellation propagates into decoding, preprocessing, native calls, generation and postprocessing. Late results are discarded. Native termination first attempts to preserve the worker; failure to stop within the configured grace triggers termination of the owned worker and explicit invalidation of affected leases. Reclaim RAM/VRAM reservations only after process/device evidence establishes reclamation. Cancellation of one job must not terminate unrelated host processes.

Service RAM/process limits, model load reservations and explicit GPU budgets remain mandatory. CUDA allocator limits are not a hard VRAM partition. Decode workers, registrar/export workers, pending input storage and KV caches must participate in the same aggregate installation resource policy rather than becoming unaccounted side processes.

## 10. Leases, persistent load and inference jobs

Connection-owned leases remain available for interactive SDK use. Residency pins add the semantics needed by a terminal command that exits:

- `residency.acquire` resolves a model and reserves an execution atomically, returning a load-job handle; its READY result returns pin ID, execution ID, expiry and placement evidence. Its default TTL is 30 minutes, configurable from 1 minute to 24 hours within caller policy. Permanent startup warm profiles remain an operator configuration.
- Pins are UID-owned and survive client disconnect, not broker restart. They consume model/device admission and bounded caller quotas (default 2 pins per UID). They are not a second copy of an already shared compatible session.
- Idempotent requests with the same caller operation ID do not double-spend reservations. Renewal extends within the allowed horizon; expiry removes the pin reference without killing an active job.
- `residency.release` removes only the caller's pin. The worker remains when other references or policy require it. Releasing a pin does not revoke a model or delete its files.
- Passing a pin to inference fixes model/execution identity. Contradictory device or model requirements return `PIN_CONFLICT`; no silent rebind. An ordinary unpinned request uses current selection policy.

`infer.submit` resolves an authorized immutable model, validates task/input and reserves queue/blob references before returning a job ID. Inference jobs are daemon-owned and UID-accessible across connections; the CLI normally waits. Deadline starts at submit, includes queueing and cannot be extended by reconnecting. `job.get`, `job.wait`, `job.result` and `job.cancel` are separate from registration-job administration and enforce UID ownership.

An inference job has QUEUED, PREPROCESSING, RUNNING, POSTPROCESSING and terminal SUCCEEDED/FAILED/CANCELLED/DEADLINE_EXCEEDED states. A control timeout is distinct from the underlying job deadline. Result retention is 5 minutes after completion, max 16 MiB per UID and 64 MiB service; result references can be released early. Overflow must be detected before promising an unavailable successful result. Ordinary initial results are atomic; generation-event streaming can be added later without blocking complete bounded generation.

SIGINT in a waiting CLI sends cancellation and waits for a bounded acknowledgement; if it cannot confirm cancellation, it prints the job ID and `cancellation_pending` rather than claiming computation stopped. Broker restart marks previous epoch handles stale and reports interrupted work; it does not replay inference inputs or registration publication without transaction recovery rules.

## 11. IPC, errors, receipts and SDKs

Preserve four-byte big-endian framing, strict UTF-8 JSON, duplicate-key rejection and peer credentials. A protocol-1 bootstrap `hello` with ordered supported versions negotiates version 2 only when both sides offer it; its response remains a version-1 envelope. All subsequent requests/replies use the selected version. A legacy client offering only 1 retains the existing methods, envelopes and limits; new capability fields must not break strict legacy validation. New clients must fail clearly or use supported legacy tasks when the daemon only offers 1.

V2 retains 256 KiB request and 4 MiB response frames; media travels through the bounded chunk methods. Listing/progress paging respects these limits; initial task results must fit one response frame. Control methods cap waits at 30 seconds and use bounded timeouts. Long work uses jobs; it does not require oversized framing timeouts. Registration/control authority remains on its separate endpoint.

V2 result receipts include request/job and server-epoch IDs, model and execution IDs, catalogue generation, task, vector-space ID when applicable, declared/effective placement for each network role, processor/decoder versions, effective task options, input transformation accounting, truncation and finish reason, and queue/decode/preprocess/network/postprocess/total durations. Do not return secret paths, tokens, raw inputs or internal model-file descriptors. A supported generation request ending at its declared token ceiling is successful with `finish_reason=length`; deadline/cancellation failure is not disguised as a successful complete result.

Stable errors include NEEDS_INPUT, NEEDS_ADAPTER, NEEDS_EXPORT, NOT_CERTIFIED, UNSUPPORTED_FORMAT, UNSUPPORTED_MODALITY, AMBIGUOUS_INPUT, INPUT_LIMIT, PROFILE_MISMATCH, PIN_CONFLICT, UNAUTHORIZED, RESOURCE_EXHAUSTED, BACKEND_UNAVAILABLE, BACKEND_INCOMPATIBLE, DEADLINE_EXCEEDED, CANCELLED, STALE_HANDLE and SERVICE_UNAVAILABLE. A decoder accepting the file but a model rejecting its modality must distinguish those stages.

Python and C clients must support the same typed tasks, media upload, job lifecycle, residency and error semantics. C buffer ownership remains explicit. Ordinary file input is opened by the caller process; neither SDK imports tokenizers, runs models, decodes media or reimplements pooling. New C APIs are additive and preserve the existing ABI. The terminal CLI uses these daemon APIs and is tested from an independently installed wheel/executable outside the source directory.

## 12. Candidate catalogue and certification

The following models were targets for version 0.3. See the [current catalog](../../docs/catalog.md) for release-supported installations.

| Pattern | Checkpoint | Role |
|---|---|---|
| Text embedding | Qwen/Qwen3-Embedding-0.6B; microsoft/harrier-oss-v1-0.6b | Preserve current reference/vector-space behavior. |
| Image/text dual encoders | google/siglip2-base-patch16-224 | Real natural-image/text scoring and processor parity. |
| Mixed-modal embeddings | Qwen/Qwen3-VL-Embedding-2B | Text, image, text+image, video and text+video retrieval. |
| Speech recognition | openai/whisper-large-v3-turbo | Multi-network speech procedure, common audio formats. |
| Visual/text instruction generation | Qwen/Qwen3-VL-2B-Instruct | Text-only and visual-conditioned iterative inference. |

Qwen/Qwen3-ASR-0.6B is the required additional architecture feasibility target: inspect/export/prototype the independent reference path and record concrete compatibility results. Full serving certification follows if that path succeeds; a feasibility failure must be reported and cannot weaken required audio support through the primary speech target. Larger family variants are additional certifications rather than automatically inherited support.

Every core advertised checkpoint must execute on real CPU and RTX 3090 at an explicitly bounded certified shape/duration/precision profile. Different profiles may be required per device, but different vector spaces cannot be silently substituted. No tiny fixture or fake provider is a substitute for checkpoint acceptance. If a mandatory candidate proves infeasible under ONNX, record the blocking evidence and require an explicit target substitution decision; do not label the full release complete by dropping its task pattern.

Certificates pin source/export/processor/codec builds, actual network placement, tested input combinations/limits, numerical or task-specific tolerances, reference implementation, dataset/fixture digests, resource measurements and failures. Global release tests must include all required formats; each model advertises only tested compatible combinations. Model-specific thresholds are fixed before acceptance measurement, not relaxed afterward to turn failures into passes.

Test layers:

1. Fast deterministic tests for catalogue/identity/schema/policy, decoder metadata, framing, queueing and state transitions.
2. Small real networks for tensor semantics, procedural loops, cancellation and provider boundaries.
3. Actual checkpoint tests comparing raw-input processing and final results against independent HF-family reference implementations.
4. End-to-end installed CLI/SDK tests, codec fixtures, real CPU/CUDA placement, concurrent users and installation/rollback.

Lossless container variations can compare equivalent decoded content. Lossy encodings require signal/task tolerances rather than exact transcript/vector equality. Embeddings require numerical, normalization, ordering and retrieval tests. ASR requires fixed multilingual speech/silence fixtures, declared WER/CER and segment-time tolerances where timestamps are supported. Generation compares processor inputs, bounded intermediate logits/reference outputs and deterministic decoding with explicit near-tie handling; greedy decoding alone does not guarantee byte-identical text across floating-point backends.

## 13. Acceptance matrix

| ID | Required evidence |
|---|---|
| P01 | One-command HF add resolves, validates, publishes and grants the permitted caller usable access; inference remains offline afterward. |
| P02 | Repeat add/resume, changing remote branches, concurrent names, interrupted download/export/commit and audit recovery preserve pinned and atomic results. |
| P03 | Missing semantics request exactly the unresolved values; unsupported schemas/code/exports fail specifically; overrides produce a complete inspectable lock. |
| P04 | Recipe defaults/overlays, processor substitutions and execution-only changes obey identity rules; unchanged legacy vector spaces are preserved. |
| P05 | Raw text/image/audio/video and mixed inputs reach the daemon from CLI, Python and C; model-specific preparation never occurs in the clients. |
| P06 | Every listed format/codec fixture is decoded end to end; orientation, alpha, channels, sample rates, timestamps, frame selection and audio-track policy are checked. |
| P07 | Input handles enforce UID ownership, sequential/idempotent upload, quotas, expiry, job references and restart cleanup; malformed inputs cannot bypass decoded-resource bounds. |
| P08 | Actual core checkpoints pass independent processor and task-output comparisons; limits, precision and source revisions match their certificates. |
| P09 | Multi-network prefill/decode, state isolation, output decoding, token caps, stopping, speech chunking and deterministic reference tests pass. |
| P10 | CPU/CUDA selection uses measured full-pipeline costs; strict device/fallback rules cover all network roles; absent NPU is explicitly unavailable. |
| P11 | No concurrent double reservation; media, model and KV-cache budgets cover cold/warm pipelines and decoding side processes; external GPU contention yields bounded failure. |
| P12 | Queued/preprocess/native/decode/postprocess cancellation and deadlines are truthful; shared sessions recover or fail explicitly and owned GPU memory is observed reclaimed. |
| P13 | CLI load survives CLI exit through a bounded pin; renewal/unload/expiry/name update preserve other callers and immutable identities. |
| P14 | Detached jobs, reconnect, stale epochs, result retention, SIGINT and progress framing behave as specified without accidental execution replay. |
| P15 | Both strict protocol-1 clients and new protocol-2 Python/C/CLI clients pass malformed input, identity-substitution and connection-failure cases. |
| P16 | Installed CLI resolves the intended socket, has clean machine output/exit codes, and completes raw-file inference outside the source tree. |
| P17 | System/user deployment, protected publication, codec/runtime dependency manifests, upgrade, backup and rollback pass; old DB bindings are unchanged. |
| P18 | Release report distinguishes candidate recognition, real model certification, mocked policy checks, codec limitations and untested hardware. |

Next-build completion requires all P01–P18 plus the preserved 0.2 applicable regressions. Implementing only the terminal wrapper, generic tensor handling or text preprocessing does not satisfy the multimodal release.

## 14. Implementation sequence and deliverables

A. Model-package/recipe types, identity/legacy mapping, v3 atomic catalogue/grants and source-resolution jobs.

B. Version-2 IPC, installed CLI and Python/C additions, residency pins, jobs, bounded uploads and result lifetime.

C. Common media decoding, task adapters and package resource estimation; migrate existing text pipelines without changing their vector spaces.

D. Image/text and mixed-modal embedding procedures; controlled exports and real CPU/CUDA reference tests.

E. Bounded multi-network generation and speech procedures, cache accounting, scheduling/cancellation, and checkpoint acceptance.

F. Full installed end-to-end/codec matrix, production publication/deployment/rollback, dependency locks and operator documentation.

Deliver source, schemas, resolved recipe examples, CLI help/completion, public SDK declarations, package manifests, independent fixtures, execution/capability certificates, exact runtime/export/codec dependencies, device measurements, deployment artifacts and a limitations report. Preserve working release 0.2 during staged validation.

## 15. Source context

User discussion and the local 0.2 implementation establish the requirements and migration baseline. HF cards below establish candidate task/processor families, not our ONNX compatibility:

- [Qwen text embeddings](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) and [Microsoft Harrier](https://huggingface.co/microsoft/harrier-oss-v1-0.6b).
- [Google SigLIP2](https://huggingface.co/google/siglip2-base-patch16-224).
- [Qwen multimodal embeddings](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B).
- [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo).
- [Qwen ASR](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) and [Qwen visual instruction generation](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct).

The model catalogue can evolve through explicit pinned updates. This specification does not depend on a claim that any one checkpoint remains the universal state of the art.

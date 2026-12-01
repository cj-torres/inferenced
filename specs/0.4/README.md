# Inferenced 0.4 — local package preparation and execution

Proposed implementation contract · 9 September 2026 · revised for standalone operation, portable model.json packages and compact catalogue.json registration. Specification only; not a claim of implemented capability.
Offline capability means registered models operate without internet access or a package manager. It does not require a permanent operating-system network block on the supervisor. Temporary network denial may be used to verify independence; worker isolation is a separate execution policy.


The user requested a lightweight Hugging Face downloader that bundles models through inference calls. This revision moves all model interpretation, package assembly, export and validation behind the daemon API. `hf-infget` resolves and downloads upstream files and orchestrates those calls. It never runs a network, tokenizer, media processor or model exporter.

Companions: [JSON manifests and storage](storage.md), [API contract](ipc.md), [acceptance and migration](acceptance.md), [schemas and examples](examples/README.md), [validation report](validation.json).

## 1. Authority and relationship to 0.3

This proposal supersedes the acquisition, package-preparation ownership and command naming in [0.3](../0.3/README.md), particularly sections 1, 3–5, 8 and 14 and the registration/update portion of its [IPC contract](../0.3/ipc.md). It does not remove unfinished 0.3 requirements. Its natural-input schemas, media formats and limits, execution procedures, CPU/GPU/NPU rules, scheduling, residency, result fidelity, authorization, Python/C compatibility and core checkpoint targets remain normative except where explicitly refined here. [Acceptance mapping](acceptance.md) resolves the old P01–P18 gates.

MUST requirements are implementation acceptance gates. Numeric limits in this document are proposed limits to test, not current measured capacities. Existing working services, legacy vector-space identities and external database bindings remain the migration baseline. This document neither reports a finished rewrite nor initiates a service rename or installation.

## 2. Names and public components

| Component | Name | Responsibility |
|---|---|---|
| Persistent service executable | `inferenced` | Catalogue, package preparation orchestration, resource monitoring/admission, residency and inference |
| systemd unit | `inferenced.service` | Supervise the service and its bounded workers |
| General CLI | `inference` | Thin transport/UI for local preparation, registration, monitoring and inference |
| HF application | `hf-infget` | HF resolution, authentication, downloads, transfer and orchestration |
| Shared client libraries | Python and additive C APIs | Strict transport, file transfer, jobs, progress, cancellation and typed results |

`hf-infget` is an ordinary executable. It has no always-running service, daemon plugin or mandatory resident scheduler. Both clients use the same versioned daemon APIs. An MCP adapter is another client, with no separate acquisition or execution implementation.

## 2a. Standalone daemon and replaceable package managers

`inferenced` MUST be independently installable and operable without `hf-infget`, any other package manager, HF access libraries, HF credentials or an Internet connection. It MUST NOT discover, launch, import, invoke, callback into or depend on the availability of a package-manager application. No service-unit dependency, startup hook, repair operation, model load or missing-asset path may invoke one. Clients initiate every acquisition/preparation interaction; the daemon returns missing requirements as data.

The stable dependency direction is:

```text
hf-infget -------------------+
future registry client ------+--> generic local package API --> inferenced
local file/bundle client ----+                                  |
                                                      registered models
                                                               |
                                                   load / run / monitor
```

HF is the first acquisition client targeted by this revision, not a constraint on the daemon's source provenance or registration protocol. This explicitly replaces 0.3's HF-only acquisition restriction at the daemon boundary. A future package manager can retrieve bytes from its own source and use the existing inventory/transfer/plan/prepare/register APIs without modifying inferenced or installing a provider plugin in it. Source provenance uses an open provider namespace and opaque reference/revision strings; the daemon treats them as descriptive claims, not URLs or provider-specific instructions. Verified file hashes establish local content identity.

A new model source does not necessarily mean a new model architecture. A different package manager supplying an already supported package/architecture requires no serving changes. A genuinely new architecture, preprocessing contract or execution procedure may require a new installed adapter independently of the source used to obtain it. A known recipe may use a source label as a hint, but supported local/third-party imports must work with an explicit recipe and verified compatible contents without an HF repository label.

Preparation APIs are optional conveniences used by package managers and local clients; they are not required on the ordinary load/inference path. An independently assembled conforming local bundle can be transferred for validation/registration without pretending to be an HF repository or having been created by hf-infget. Local compatibility and integrity checks still apply. Export/reference worker runtimes are required only for the preparation/revalidation procedures that need them, not as unconditional dependencies of starting the supervisor or executing otherwise complete registered packages. Removing a package manager or its cache must not break a registered package's self-contained serving assets.

## 3. Sketch: one import

```text
User: hf-infget import OWNER/REPO --name search
  |
  +-- hf-infget: resolve revision -> immutable HF commit; obtain file inventory
  |
  +-- inferenced: create durable source session; plan required metadata assets
  |      returns exact files needed, or precise unsupported/needs-input outcome
  |
  +-- hf-infget: download requested files from that pinned commit; stream bytes
  |
  +-- inferenced: read local metadata in a bounded offline worker; refine plan
  |      returns required weights, processor assets, limits and preparation cost
  |
  +-- hf-infget: download and transfer the remaining requested assets
  |
  +-- inferenced: freeze preparation plan and source digests
  |      -> assemble -> controlled export if needed -> reference comparison
  |      -> hardware compatibility checks -> immutable prepared package
  |
  +-- hf-infget: request atomic registration under "search"
  |
  +-- inferenced: publish name + package/execution records + authorized access
  |
  +-- hf-infget exits; inferenced can load/run the package entirely offline
```

Initial planning and refinement are one repeated API operation, not an inference request. Upstream file contents are inspected only after the daemon receives a verified local snapshot. Metadata and filenames can guide a trusted recipe; they do not authorize arbitrary repository code or establish compatibility on their own.

## 4. Ownership boundary

| Work | Owner |
|---|---|
| HF API requests, access tokens, repository access errors, revision resolution | `hf-infget` |
| Download retries, upstream cache and resumable network transfers | `hf-infget`, using the HF library |
| File selection and interpretation, architecture/task recognition | Installed daemon recipes, evaluated in offline preparation workers |
| Tokenizer/processor/network selection and compatible substitutions | Daemon recipe system |
| ONNX export, independent source reference execution, parity checks | Daemon-supervised preparation workers |
| Artifact hashing and immutable assembly | Daemon artifact store; client hashes are untrusted integrity claims |
| Catalogue publication, names and caller grants | Existing protected daemon publication boundary |
| Inference preprocessing, ONNX execution and output decoding | Offline execution workers supervised by the daemon |
| CPU/GPU/NPU discovery, load/queue telemetry and resource admission | Daemon |
| Human prompts, progress display and translating local paths to bytes | Clients |

A registered model remains a complete callable package: processor assets + installed processor/procedure IDs + networks + output interpretation + task contract. Ordinary inference clients continue to send text/audio/images/video, never mandatory pretokenized tensors.

The daemon MUST NOT contact HF, download a URL, receive an HF credential or run importer code. An origin URI is provenance, never a fetch instruction. No daemon method accepts a command line, Python module supplied by the caller, or an executable recipe. Optional exporter/reference dependencies belong in separately installed worker runtimes; they need not be imported into the supervisor or installed with `hf-infget`.

## 5. Keeping hf-infget light

The importer implements a generic state machine:

1. Resolve explicitly supplied HF repositories/revisions and obtain their bounded inventories using the HF library. Resolve moving refs once per import; all subsequent reads use the commit.
2. Create a daemon source session and transmit the inventory.
3. Call `packages.plan`. If it returns `NEEDS_ASSETS`, fetch exactly the requested inventory entries and upload them, then plan again. If it returns `NEEDS_INPUT`, prompt for only the daemon-supplied typed fields or return them in noninteractive mode.
4. Once a READY plan is complete, call `packages.prepare` and follow its job.
5. Call `registration.commit` with the prepared package and requested name. Print the final immutable IDs and caller-access outcome.

No architecture catalogue, filename heuristics, pooling logic, tokenizer selection, export logic, runtime/provider ranking or model-quality judgement belongs in the importer. It may contain HF-specific normalization and access diagnostics. It may display a daemon-supplied JSON field schema; it must not invent missing semantic values.

Required installation dependencies are the shared inference client, HF access library and their ordinary transport dependencies. The importer dependency closure MUST NOT require torch, transformers, onnx, onnxruntime, tokenizers, image/audio codecs or a GPU driver. This restriction concerns the importer environment, not bounded daemon preparation runtimes. File streaming must use bounded buffers independent of model size; disk cache use is separately accounted for.

HF's own cache is permitted. Cache objects may be symlinks: the client opens the resolved file as an unprivileged caller, verifies a regular file and uploads its bytes; it does not forward a cache path or a symlink for the daemon to follow. Source changes during transfer must cause integrity failure or yield an independently verified immutable snapshot. The daemon never trusts a client claim that an upstream cached object was previously verified.

## 6. Planning and customization

Planning selects among installed recipes and examines only staged local assets. A source inventory contains untrusted repository-relative paths, sizes and optional upstream digests. Initial discovery can request config/tokenizer/processor metadata before determining which weight format/shards are needed. The importer MUST NOT pre-download all weights just because their extensions look familiar.

A plan contains: pinned source-set ID, recipe/version, task, necessary asset IDs and roles, unresolved fields, resolved setting origins, semantic contract draft, planned graph roles/exporter ID, target device classes, declared resource bounds and capability exclusions. The plan has a digest and revision. A READY plan binds every selected asset's daemon-computed digest and cannot change when more source files are staged.

Metadata rounds are bounded to 16 and must make progress. A repeated request for already verified identical assets without a new unresolved dependency fails `PLAN_STALLED`. Unsupported families fail `NEEDS_ADAPTER`; a recognized recipe with no usable controlled export fails `NEEDS_EXPORT`. An asset inventory missing a necessary file returns `NEEDS_INPUT` with the asset role, not an invented URL or a best-guess replacement model.

Users may supply daemon-defined settings through `hf-infget --recipe` or `inference prepare --recipe`. Keep the distinction between request options, name scheduling defaults, semantic preprocessing changes and component substitutions from 0.3. Unknown fields fail with allowed keys/types. The daemon resolves their origins and identity effects. Processor substitutions reference explicitly added, pinned source assets. A plan cannot silently introduce a second upstream repository; adding one is an explicit user selection, then a new pinned source-set version.

No source file is executed as repository code. Source-specific adapters and exporters are reviewed installed software. `trust_remote_code=True`, pickled model loading and arbitrary import hooks are outside this release's supported preparation contract. A model requiring them receives a specific unsupported prerequisite.

## 7. Durable staging and large model files

Model staging is separate from short-lived inference media uploads. Inference's 64 MiB blob ceiling and restart cleanup cannot be applied to multi-gigabyte model files.

Required v1 model transfer uses framed control RPCs with at most 128 KiB decoded chunks. The shared SDK owns streaming/retry mechanics. No filesystem path or URL is opened by the daemon on behalf of a client. Optional future FD transfer must negotiate a separate capability and preserve the same snapshot, ownership, digest and quota rules; it is not required for this revision.

A source session's inventory is immutable after sealing; staged asset availability grows monotonically as individual transfers commit. The daemon hashes received bytes, verifies inventory size and any supplied SHA-256, writes a private staged object, and atomically exposes it to planning only after commit. Exports have separate derived manifests and never overwrite source assets. Cross-UID existence of deduplicated bytes is not disclosed through an authorization shortcut.

Proposed upper bounds, always reduced by installation/caller policy and available reserved capacity:

| Resource | Ceiling/default |
|---|---:|
| Source descriptors in one source set | 16 |
| Inventory files across the source set | 8192 |
| Inventory entries per append RPC | 128; entire request still <= 256 KiB |
| Individual model asset | 64 GiB |
| Bytes actually selected/staged per source set | 128 GiB |
| Partial asset transfers per UID / service | 4 / 16 |
| Source sessions per UID / service | 4 / 16 |
| Unreferenced staging retention | 24 hours idle; maximum 7 days from creation |
| Concurrent preparation jobs per UID / service | 1 / 2, subject to aggregate resource admission |
| Preparation job deadline | Default 2 hours, operator maximum 24 hours |
| Planning metadata decoded bytes | 32 MiB per job, within worker memory limits |

Full upstream inventory sizes do not reserve or download all upstream files. Reserve each selected transfer's disk bytes before accepting it. Before preparation, reserve estimated additional artifact, temporary and reference storage; existing staged bytes remain accounted separately. Announce peak disk requirements and distinguish client HF cache from daemon source/artifact copies. Admission can exploit verified deduplication internally but cannot assume source and export bytes coincide. Shared filesystems require a free-space safety margin even though the importer is outside daemon cgroups.

Durable source IDs and prepared handles survive daemon restarts under UID authorization. Upload offsets and acknowledged chunks must be recoverable; an acknowledgement cannot promise resumability unless its data and journal checkpoint are durable. On reconnect, use the daemon's authoritative next offset. Restart never implicitly re-executes a preparation job or retries publication under a new key.

## 8. Preparation, certification and resources

The supervisor schedules trusted offline workers for metadata inspection, assembly, export, source reference execution and executable validation. It MUST NOT deserialize tensors or perform heavy export in the event loop. Workers have no network access or HF credentials; source snapshots are read-only, scratch/output directories are bounded and private.

Because preparation is performed through the daemon, it shares the same RAM/GPU/NPU/disk/process admission ledger as inference. Admission atomically reserves capacity before starting a worker. Importers need no external GPU-reservation protocol. System monitoring stays focused on device health/availability, aggregate memory pressure and owned jobs/workers; this split does not add unrelated system administration.

The default preparation class is background. It cannot evict an active request or override an explicit residency pin. It may wait in `PAUSED_RESOURCE`, use CPU if the selected recipe/target permits, or return an actionable resource error. Foreground priority does not exempt preparation from resource limits. An export blocked in a native call has the same truthful cancellation/reclamation obligations as inference; killing an owned helper must not kill unrelated processes.

A preparation job runs `QUEUED -> INSPECTING -> ASSEMBLING -> EXPORTING (if required) -> REFERENCE -> VALIDATING -> CERTIFYING -> PREPARED`. `PAUSED_RESOURCE` records the resume phase. `NEEDS_INPUT`, `NEEDS_ADAPTER`, `NEEDS_EXPORT`, `FAILED`, `CANCELLED`, `DEADLINE_EXCEEDED` and `INTERRUPTED` are explicit terminal/recoverable outcomes as applicable. Resume reuses completed content-addressed outputs only after validating their complete derivation record. Interrupted unsealed exports are never treated as valid artifacts.

Preparation success means at least one execution is compatible and admitted by the installation policy. The result enumerates requested hardware targets individually as certified, unavailable or failed, with evidence and limitations. `require_all_targets` makes any requested uncertified target prevent PREPARED success. The full release still requires the core CPU/CUDA matrix; one successful user import is not full release acceptance.

Compatibility tests verify processor inputs and model outputs against independent reference execution under declared numerical tolerances. They do not judge whether a model's answer is good. Ground-truth WER/CER, retrieval relevance and answer correctness may be recorded as observations but cannot block registration or cause output correction. Silence hallucinations must be returned as produced. Declared mathematical output processing, token decoding, EOS rules and opt-in task parameters remain part of the model contract; unrequested semantic correction does not.

## 9. Package identities and execution evidence

Retain the separate `model_id`, `artifact_id`, `execution_id` and embedding `vector_space_id` from 0.3. Names and import paths are not identities. For newly prepared packages, semantic reference-component identity is based on verified component bytes and declared semantic configuration; the download mechanism and provenance label alone do not change it. HF commits remain pinned provenance. Do not recalculate existing legacy/package identities solely to migrate the catalogue; preserve their versioned identity domains and compatibility mappings. Daemon-generated packages include sufficient offline processor assets, network-role mappings, input/output contracts, recipe/implementation versions, all file hashes, provenance and derivation records.

Source provenance distinguishes a resolved upstream commit claimed by the importer from locally verified file bytes. Hashing a file proves its bytes, not its authorship. Where an upstream file digest is available, the importer passes the algorithm/digest claim and the daemon verifies supported algorithms; absent upstream checksums are disclosed, never invented. Hardware compatibility evidence and cryptographic publisher attestation are distinct concepts.

Use separate versioned identity domains for source set, source snapshot, preparation plan, semantic model, artifact set, execution, certificate and performance observation. A source snapshot digest binds the sealed inventory plus selected verified file digests; a plan binds its settings and consumed snapshot. Each derived artifact records source digests, installed exporter build/options and graph hashes. The manifest/schema syntax alone is not an authorization or compatibility certificate.

Execution identity MUST bind all actually relevant serving components, including processor/procedure implementation, common decoders used by the advertised modalities, concrete networks, runtime/native libraries and provider/device settings. It MUST NOT depend on importer code, UI code, HF access-library versions, export-only dependencies, test fixture files or unrelated task adapters. Exporter versions belong in derivation/evidence; changed network bytes still change artifact/execution identity. Changes to serving semantics require the appropriate model/vector-space identity change.

Changing only the importer must leave usable serving certificates intact. Changing a shared serving dependency invalidates exactly its dependent executions. New tests or performance observations create updated evidence rather than arbitrary model identities. Track certificate revision and dependency validity separately from catalogue registration. `models.describe` MUST distinguish REGISTERED from RUNNABLE and report `REVALIDATION_REQUIRED` with relevant component reasons. A stale certificate must not appear merely as a generic capacity failure.

Revalidation uses local source/artifacts through `packages.revalidate`, without redownloading or mutating a model's semantic identity. A successful check publishes new execution evidence atomically; failures preserve historical evidence and block only affected executions. Clients can continue using an unaffected certified variant.

## 10. JSON registration, storage and updates

The persistent design is explicitly JSON-based. Every immutable package has a `model.json` describing its processor, networks, callable contract and complete relative-path/hash inventory. `catalogue.json` is a compact, atomically replaced snapshot of registered package/model IDs, friendly names, grants and execution/certificate references. Binary weights and processor assets remain separate files. [The storage contract](storage.md) fixes the directory layout, schemas, identity calculation, registration transaction, startup checks and recovery behavior.

```text
<configured-storage-root>/
  catalogue.json
  packages/<package-digest>/model.json
  packages/<package-digest>/networks/...
  packages/<package-digest>/processor/...
  certificates/<certificate-digest>.json
  sources/...
  staging/...
  journals/...
```

The proposed system default is `/var/lib/inferenced`, with a configurable root on another drive and a per-user installation default defined in the storage contract. No current storage is moved by this specification. Relative package paths make bundles portable. Neither package managers nor callers edit the live catalogue as their installation interface.

Users and independent package managers may author a conforming model.json and submit its directory through `inference register --bundle DIRECTORY --name NAME`. The client transfers bytes; `packages.import` validates the supplied package locally. Alternatively `packages.prepare` constructs it from source assets. Both return an opaque UID-owned `prepared_id` and immutable `package_id`. Preparation/import is separate from registration and causes no name, grant, preload or database side effect.

`registration.commit` consumes the prepared_id, name/defaults and expected name binding. It rechecks authority, integrity and execution evidence; seals package/certificate files; then atomically replaces one catalogue generation containing the package/model/execution references, name and permitted caller grant. REGISTERED is acknowledged only after that generation is durable and recognized. Name conflicts never silently overwrite another package, and operation keys resolve retries or lost acknowledgements.

The daemon restores registrations by reading its JSON files after restart. Missing files or stale execution evidence produce precise unavailable/revalidation states; they never trigger hf-infget or another package manager. Editing sealed files is an integrity failure. Intentional modifications are submitted as new packages, preserving old pins and immutable IDs. Unloading is distinct from unregistering and garbage collection.

Updates still prepare a newly pinned source revision or independently supplied package, preview the old/new identity/default differences, then activate using compare-and-swap. Names bind an exact model and package. Existing leases/pins and external vector bindings are never silently retargeted. Policy may return NEEDS_AUTHORIZATION for publication while retaining a prepared package; already authorized operators do not acquire a new confirmation requirement from this design.

## 11. Proposed CLI

```sh
# One command: HF resolution/download plus daemon preparation/registration.
hf-infget import google/siglip2-base-patch16-224 --name image-score --task scoring
hf-infget import openai/whisper-large-v3-turbo --name speech
hf-infget import Qwen/Qwen3-VL-Embedding-2B --name visual-search

# Inspect a plan; this may fetch requested metadata, but never weights/exports.
hf-infget plan OWNER/REPO --task embedding --json

# Resume uses the original pinned commit and original idempotency keys.
hf-infget resume IMPORT_ID
hf-infget status IMPORT_ID
hf-infget cancel IMPORT_ID

# Prepare supplied local files using exactly the same daemon recipe engine.
inference prepare ./source-directory --recipe recipe.json --json
inference register PREPARED_ID --name local-model

# Independently callable model lifecycle and natural-input inference.
inference models
inference inspect speech --resolved
inference load speech --device auto --ttl 30m
inference transcribe speech --audio recording.mp3
inference unload speech
inference status

# Refresh serving compatibility after a relevant runtime change.
inference revalidate speech --device gpu

# Updates prepare first; explicit activation uses the frozen proposal.
hf-infget update speech --revision REF --preview
inference activate PROPOSAL_ID
```

These are specified commands, not the current candidate's help output. `inference prepare` opens local files in the client and transfers bytes; the daemon is never handed `./source-directory` as an openable host path. A portable conforming bundle, whether daemon-produced or independently assembled, uses `inference register --bundle DIRECTORY --name NAME`; its model.json and payload files are transferred, inspected and locally validated before publication. It does not import someone else's device certificate as authoritative.

`hf-infget` saves a private import journal with its import ID, pinned revisions, selected source IDs, plan/job/package/proposal IDs, transfer checkpoints and mutation keys. No credential is persisted in that journal. Its progress encompasses download, daemon preparation and registration, while identifying who owns each phase. Percentage is reported only for measurable work.

Importer options include `--revision`, `--task`, `--recipe`, repeatable `--target cpu|gpu|npu`, `--require-all-targets`, `--non-interactive`, `--json`, `--timeout`, and `--prepare-only`. If targets are omitted, the importer forwards the daemon-advertised default preparation target classes; it does not discover or rank hardware itself. `--prepare-only` stops with a PREPARED handle and immutable package ID and performs no registration. `--detach` is supported only after all requested assets are staged and a daemon-owned preparation job exists; it cannot promise continuation of an unfinished network download after the importer exits. The journal records the chosen terminal intent, but detached work never automatically commits a name; resume performs registration with the saved key.

Source transfer/download and metadata planning do not consume a BUILD job deadline before that job exists; the importer's overall timeout still covers the whole operation. A lost control connection does not cancel accepted daemon work. SIGINT defaults to cancelling the owned preparation job with bounded acknowledgement and retaining reusable verified source assets. `cancel IMPORT_ID` stops owned network work and requests daemon cancellation; it cannot undo an already committed registration. Reconnecting/resuming always queries state before retrying a mutation. Registration consumes the remaining overall deadline only before commit begins; once committing, timeout is an unknown outcome resolved through the durable key, not proof of failure.

Client endpoint selection, stdout/stderr discipline, bounded waits and exit statuses inherit 0.3. `NEEDS_AUTHORIZATION` maps to exit 5; `REVALIDATION_REQUIRED` maps to 4. Both executable names must work outside the source directory.

## 12. Deliverable and completion boundary

Implement the new control API and independent importer without renaming away unfinished serving work. Deliver separate installable packages/dependency locks, executable help, API/schema fixtures, source/plan/package examples, resource and failure tests, dependency-scoped certificate tests, installed CPU/CUDA raw-media runs and system/user migration/rollback artifacts.

The complete next release requires [R01–R28](acceptance.md) and all inherited applicable P01–P18 checks. A lightweight downloader, a new name, or a successful reference run alone is not completion. Model execution quality is outside the daemon's responsibility; faithful execution, bounded resource use and truthful compatibility reporting are inside it.

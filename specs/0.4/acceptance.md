# Acceptance and migration

Normative companion to [Inferenced 0.4](README.md). No test below is reported as passing merely because this specification or its examples validate.

## Required new evidence

| ID | Acceptance gate |
|---|---|
| R01 | In a clean client environment, install hf-infget without model runtimes/processors/codecs. Import succeeds using only HF access and the shared daemon client; static dependency and runtime import checks confirm the boundary. |
| R02 | Instrument an actual pinned HF import: the client downloads daemon-requested metadata first, then precisely selected weights/assets. It does not contain family dispatch or export logic. A warm-cache repeat and a genuine cold network download are reported separately. |
| R03 | Disable network access for supervisor/preparation/inference workers; import still completes through client-supplied bytes. Canary HF credentials never appear in daemon environments, files, logs, IPC or child processes. |
| R04 | Repeat planning, ambiguous tasks, missing shard/assets, metadata conflicts, schema-driven questions, explicit processor substitutions and unsupported families behave as specified. No-progress loops stop within the bound. No silent second repository or unpinned source is introduced. |
| R05 | Real multi-gigabyte transfers resume after importer and daemon interruption with acknowledged bytes preserved. Duplicate/gapped/conflicting chunks, source mutation, dishonest length/digest, quota exhaustion and source expiry fail safely. Memory use does not scale with asset size. |
| R06 | A local source import and equivalent HF import invoke the same recipe/assembly implementation and yield the same semantic/artifact identities for identical semantic inputs; origin-only differences are disclosed and follow the declared identity policy. |
| R07 | Preparation is separately observable from publication. A PREPARED package can be inspected, released or registered later, and has no implicit name/grant/load/DB side effect. |
| R08 | Actual supported exporters and reference programs run only in bounded offline daemon-owned workers. Unsafe repository code/pickle/paths/external-data references are rejected. Failed partial exports cannot be reused as complete artifacts. |
| R09 | Preparation competes through the shared RAM/GPU/disk ledger. Concurrent imports and inference cannot double-spend reservations; background jobs wait without violating active requests or pins. Native cancellation/restart reports observed reclamation. |
| R10 | Commit/name/default/grant is atomic, peer-UID authorized and durable. Lost acknowledgements, same-key retries, concurrent creators/updaters, publisher interruption and source release cannot produce partial or duplicate registration. |
| R11 | Changing hf-infget, its HF dependency, UI, export-only tools or unrelated task adapters does not invalidate unchanged serving executions. Changing a relevant serving component does invalidate affected executions and produces REVALIDATION_REQUIRED with specific reasons. |
| R12 | Offline revalidation preserves model/vector identity when semantics are unchanged; changed semantics require new registration. Missing retained reference assets produce NEEDS_ASSETS, not network fetch or invented verification. Valid unaffected variants remain usable. |
| R13 | Silence and other deliberately poor model outputs are faithfully returned. Ground-truth WER/CER/relevance/answer quality is observational. Shape, numerical, procedural and output/reference fidelity remain gates. |
| R14 | Importer disconnect/SIGINT/detach/resume have phase-specific behavior. Detach never promises continued unattended client downloading. Durable keys prevent accidental publication replay; cancel after commit reports the actual committed outcome. |
| R15 | Python/C SDKs implement the new generic control/file/job operations with bounded streaming, strict framing and explicit ownership. Actual CLI calls use them; no alternate in-process inference/export path. |
| R16 | Registered versus runnable states, per-target failures, graph fallback, dependency validity and CPU/GPU/NPU placement are accurately exposed. Listing registered stale packages cannot imply they are immediately executable. |
| R17 | Frozen update previews show old/new identity and defaults; activation uses compare-and-swap. Existing leases/pins/DB bindings retain immutable IDs. Current catalogue generation conflicts produce a refreshable proposal outcome. |
| R18 | Separate installed executables work outside the repository. User and system deployments have explicit endpoint choice, protected publication, dependency separation, backup/rollback and documentation. Importer does not require a daemon unit of its own. |
| R19 | All inherited real checkpoint, modality, codec, inference scheduling/cancellation and legacy-regression gates pass; preparatory PyTorch references do not count as ONNX or end-to-end daemon acceptance. |
| R20 | Release evidence names exact source/model/runtime/device IDs and tested bounds, separates syntax/mocks/references from real executions, and lists unsupported architectures/hardware. It makes no claim of universal Hugging Face support. |
| R21 | Install/start inferenced with no hf-infget executable, HF library or package-manager service available. Register an independently assembled supported local bundle, load/run it, restart and run again offline. Remove all importer caches; inference remains usable. Missing source assets return data/errors and never invoke an importer. |
| R22 | A minimal second client using a previously unknown provider namespace imports identical supported assets through the unchanged generic APIs. Recipe resolution with explicit local settings and content validation succeeds without an HF label. No daemon code change, provider plugin, outbound call or package-manager callback occurs. |
| R23 | Sealed model.json and payload inventory validate; unknown fields, mismatched IDs/hashes, missing/unlisted files, symlinks, external-data escapes and arbitrary processor code are rejected. Hand-authored and daemon-prepared bundles use the same registration checks. |
| R24 | Catalogue is compact JSON with consistent package/name/grant/execution references. Test crashes around each flush/rename/acknowledgement: only whole generations become visible; orphan sealed packages never auto-register. Lost acknowledgements return the actual committed result. |
| R25 | Restart from catalogue plus immutable packages/certificates restores registrations offline without a package manager or its cache. Missing/corrupt individual assets isolate failures; malformed initial catalogue fails closed; invalid live replacement exposes a reload error. |
| R26 | Move a consistent storage root and import a portable bundle on another installation: semantic/package IDs survive relocation, paths remain relative, local runtime evidence is checked and no writable importer-cache dependency exists. |
| R27 | Unload, unregister, revoke, retention and garbage collection remain distinct. Pins, active jobs, declared retention holds and snapshot backups prevent premature deletion. Backup/restore and stopped storage migration preserve a complete consistent generation. |
| R28 | Model ID, artifact ID, package ID, prepared handle and certificate ID are distinguished in schemas/API/receipts. Same-model package/default changes conflict under exact binding comparison; provenance-only package differences can reuse compatible execution evidence. |

## Mapping the existing P01–P18 contract

| Existing gate | 0.4 interpretation |
|---|---|
| P01 | `hf-infget import` supplies one-command resolve/download/prepare/register; daemon remains offline. Replaces daemon-owned network acquisition. R01–R03, R07, R10. |
| P02 | Importer journal and daemon source/preparation/publication journals jointly cover pinned revisions, interrupted phases and atomic recovery. R04–R05, R10, R14. |
| P03–P04 | Recipe inference, customization and identity logic remains in the daemon; importer only displays/forwards typed settings. R04, R06, R11–R12. |
| P05–P07 | Natural input processing, codecs, media ownership and limits remain unchanged and required. Large model transfer adds a separate durable mechanism. R05, R19. |
| P08–P09 | All core ONNX/processor/procedure/reference gates remain. Ground-truth model-quality gates are explicitly replaced by fidelity checks under the user's correction. R08, R13, R19. |
| P10–P12 | Device selection and resource/cancellation gates extend to preparation workers. R09, R16, R19. |
| P13–P14 | Residency/inference jobs remain; preparation/source/import lifecycle adds explicit durable states. R10, R14, R17. |
| P15–P16 | Preserve v1 and natural v2 behavior, negotiate new control capability, install both CLIs independently. R15, R18. |
| P17–P18 | Preserve deployment protection/rollback and legacy DB identities; publish complete scoped evidence. R18–R20. |

## Required checkpoint continuity

Do not replace existing target revisions merely because naming or architecture changes. Preserve current MiniLM fixtures and the certified Qwen3-Embedding-0.6B and Harrier legacy text contracts. Primary multimodal candidates remain Google SigLIP2 base224, Whisper large-v3-turbo, Qwen3-VL-Embedding-2B and Qwen3-VL-2B-Instruct, on real CPU and RTX 3090 at declared bounds. Qwen3-ASR-0.6B remains a separately reported feasibility target. NPU support requires an actual available tested device; the abstraction alone is not evidence.

The current 0.3 development snapshot had functioning text registration/residency/CPU/CUDA inference, stale certificates blocking currently registered SigLIP/Whisper execution, incomplete Qwen daemon publication/generation verification, and no finished permanent 0.3 install. This is migration context, not a new test report. Consult the terminal snapshot in the build archive at `work/inference-0.3/terminal-demo/README.md` for the observed commands. The split must fix certificate dependency coupling without bypassing genuine compatibility checks.

## Implementation order

1. Freeze shared API types, JSON model/catalogue schemas, identity domains, storage sealing and source/plan/package state transitions. Add source staging and preparation APIs while preserving the current inference path.
2. Move existing source inspection, recipe resolution, assembly, export and validation into daemon preparation workers. Remove networking and HF tokens from the daemon dependency/runtime path. Preserve proven algorithms and checkpoint identities.
3. Extract hf-infget as a separately installable HF client plus a small generic orchestration state machine. Use one shared SDK transfer implementation from both hf-infget and inference local preparation.
4. Separate catalogue registration from runtime validity and implement relevant-dependency evidence plus local revalidation. Update introspection/errors before relabelling existing records.
5. Run real import, recovery/resource/authority and inherited full model/codec/SDK tests. Deliver installed binaries and staged user/system upgrade/rollback.

## Migration and rollback requirements

Back up catalogue, policy, dependency manifests and daemon configuration before migration. Do not rewrite source artifacts in place. Existing legacy identities are preserved exactly. Existing natural packages are reindexed into source/plan/package metadata only when provenance/derivation can be reconstructed; missing facts are marked unknown and require local preparation/revalidation, never fabricated.

Introduce the `package_preparation_v1` capability before enabling importer orchestration. Replace source-taking `inference add` in documentation with `hf-infget import`; a temporary explicitly invoked client-side compatibility frontend may launch the installed importer, but inferenced must never invoke it. The daemon's old network acquisition endpoint must not remain an implicit fallback. Existing HF registration journals are imported as historical outcomes or recoverable source references; unfinished jobs cannot silently become successful new jobs.

Install `inferenced.service` alongside a disabled migration candidate. Never run two supervisors against one writable catalogue or one hardware reservation ledger. Switch the chosen socket/unit only after candidate acceptance. A compatibility CLI entrypoint may remain; compatibility must not start duplicate daemons or create ambiguous endpoint selection. Rollback restores the matched old catalogue/config/runtime snapshot and unit, preserving newly produced artifacts separately for later recovery. No change to external vector collections or drive formatting is part of this work.

## Documentation validation versus implementation testing

The companion validation script checks JSON Schema syntax, valid/invalid authoring examples and local Markdown links. It cannot certify resource enforcement, state transitions, actual source bytes, processor compatibility, model execution, hardware or authorization. Its report must say SPECIFICATION_VALIDATION_PASS rather than RELEASE_PASS.

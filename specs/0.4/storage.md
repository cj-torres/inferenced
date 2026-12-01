# JSON manifests, package storage and registration

Normative companion to [Inferenced 0.4](README.md). This fixes the physical storage and JSON registration design; it does not describe a completed migration of the current candidate.

## 1. The persistent source of truth

A model registration consists of an immutable package directory and a committed JSON catalogue entry. Weights, ONNX external data, tokenizers and processor configuration remain ordinary files. They are not encoded into catalogue JSON. No database server, package-manager process or upstream service is required to recover registrations after restart.

| File | Meaning | Mutability |
|---|---|---|
| `packages/<package-digest>/model.json` | Complete portable model manifest: semantic contract, processors, procedure, network roles, relative file paths and hashes | Immutable once sealed |
| Other files inside that package directory | Networks, external weights and offline processor assets named in the manifest | Immutable once sealed |
| `catalogue.json` | Authoritative generation containing registered package references, model/name bindings, execution/certificate references and caller grants | Replaced atomically by the publisher |
| `certificates/<certificate-digest>.json` | Local execution compatibility/dependency evidence; hardware-specific and independently versioned | Immutable; new evidence creates a new file |
| `journals/` | Durable source/preparation/registration operation state, idempotency outcomes and audit/recovery records | Updated through owned transaction protocols |

The daemon reads `catalogue.json` to discover registrations and reads each referenced `model.json` to interpret the package. The package manifest is not a service configuration file or executable program. No directory scan automatically grants access or registers files. A JSON record containing a model name alone is insufficient to load a model.

Disk manifests, catalogue snapshots and certificates are strict UTF-8 JSON: no duplicate keys, nonfinite numbers, comments, expression interpolation or executable deserialization. Schema version and semantic validation are mandatory. JSON Schema is syntax validation, not execution authority or a compatibility certificate.

## 2. Storage root and layout

Configuration selects one absolute `storage_root`. The proposed system-install default is `/var/lib/inferenced`; the proposed user-install default is `${XDG_DATA_HOME:-$HOME/.local/share}/inferenced`. An operator may choose a directory on the dedicated model-storage drive. These are selected product defaults, not a claim that the current candidate is installed there. This revision does not move files, select a drive, format storage or alter mounts.

```text
<storage_root>/
├── catalogue.json
├── packages/
│   └── <package-digest-hex>/
│       ├── model.json
│       ├── networks/
│       │   ├── encoder.onnx
│       │   └── encoder.onnx.data
│       └── processor/
│           ├── tokenizer.json
│           └── config.json
├── certificates/
│   └── <certificate-digest-hex>.json
├── sources/
│   └── <source-session>/...       # retained preparation/reference inputs
├── staging/
│   └── <owned-job>/...            # incomplete transfers/assembly
├── journals/
│   ├── sources/...
│   ├── preparation/...
│   └── publication/...
└── backups/                      # explicitly retained matched snapshots
```

Sockets and short-lived inference uploads remain in separately configured runtime/private spool directories. They are not portable model artifacts and must not be restored as active handles. HF caches live with the importer and are neither required nor referenced by a registered package.

All stored manifest asset paths are relative to their package root. Catalogue package locations are derived from their content digest; the catalogue cannot redirect the daemon to an arbitrary absolute path. Relocating the complete storage root and updating configuration preserves semantic/package/artifact IDs. Runtime/device changes at the destination may require new execution evidence, but do not themselves change a model's semantic identity.

The initial implementation uses one filesystem for staging-to-package sealing and catalogue replacement. If sources or scratch are on another filesystem, finish a complete verified copy into staging on the destination filesystem before sealing. No cross-filesystem move is treated as an atomic commit.

The service/publisher owns storage. User deployment restricts it to its owner; system deployment separates protected catalogue/policy writes from preparation workers. Workers receive only required read-only packages and private writable scratch. Client processes never receive direct writable access to committed storage as the registration mechanism. Owned sealed files may use ordinary read-only permissions; integrity checks must not rely on permissions alone against a privileged out-of-band edit.

## 3. model.json contract

[model-manifest.schema.json](schemas/model-manifest.schema.json) defines the portable syntax. A [complete illustrative manifest](examples/model-manifest.json) accompanies it. The fields are:

| Field | Meaning |
|---|---|
| `schema_version` | Version of this file format; initially 1 |
| `task` | embedding, scoring, transcription, generation or tensor |
| `recipe` | Installed recipe ID and version; never a Python path or repository entrypoint |
| `contract` | Recipe-validated callable semantics, input/output bounds and task settings |
| `processors` | Installed input/output processor IDs, versions, explicit settings and references to asset paths |
| `procedure` | Installed execution procedure ID and version |
| `networks` | Named roles pointing to ONNX graph paths; bounded signatures are defined by the recipe/contract and verified against graphs |
| `files` | Exact inventory of all payload files: relative path, encoded byte size and SHA-256 |
| `provenance` | Generic provider/reference/revision claims, with no downloader callback or credentials |
| `derivation` | Optional installed exporter ID/version, verified source hashes and exporter settings; for derived networks |
| `model_id`, `artifact_id`, optional `vector_space_id`, `package_id` | Versioned identities computed/verified by the daemon during sealing |

A hand-authored manifest may omit calculated identity fields. If supplied, they must match the independently calculated values; they do not override them. A sealed model.json must contain all applicable computed IDs. `vector_space_id` is required for embedding packages and forbidden for other tasks. Contract/processor settings use a small generic JSON syntax but their keys, types and meanings MUST be validated by the installed recipe. No generic pass-through setting can enable code execution or alter an unregistered semantic behavior.

The files list includes processor assets and every external weight file used by every graph, including multi-network decoders. Every network and processor asset reference must exist in that list. Every listed file must exist as verified regular bytes. Extra unlisted package files are rejected except `model.json` itself. `model.json` is not in its own payload inventory. ONNX external-data offsets/ranges and nested references must be validated against those exact assets; no external search path is allowed.

Reject absolute paths, `.`/`..` segments, empty segments, backslashes, control characters, symlinks, devices and normalized-path collisions. Payload paths cannot be `model.json` or nested under that reserved file name. Asset bytes are hashed independently during transfer and again as required by the serving integrity policy. A package may contain multiple network roles; the readable example's single encoder does not constrain speech or generation packages.

Default metadata bounds: model.json <= 4 MiB, at most 8192 payload files, 64 network roles and 128 assets per processor. The containing package obeys the 128 GiB selected-asset ceiling and smaller installation/recipe limits. Large manifests travel as assets, never as oversized control frames. Arbitrary free-text documents are assets only if a declared recipe requires them; they do not become service instructions.

## 4. Stable identities and portability

`model_id` and embedding `vector_space_id` describe semantics and verified reference components under the existing versioned identity domains. `artifact_id` hashes the sorted payload inventory (path/size/SHA-256), excluding model.json. Neither mutable names, grants, storage paths nor hardware preferences participate in these IDs.

New sealed packages have a content-addressed `package_id` with form `sha256:<64 lowercase hex>`. It hashes the versioned canonical resolved model.json with only its own `package_id` member omitted. All other required computed IDs and resolved contract fields are included. Including provenance/derivation means different provenance manifests may have different package IDs while implementing the same model/artifact/vector identity. Document that distinction rather than collapsing these identifiers.

For package_id, the domain prefix is the UTF-8 bytes `inferenced-package-v1` followed by one NUL byte. Hash that prefix plus the canonical manifest bytes with SHA-256. Canonicalization uses the existing versioned strict-JSON canonical encoder (UTF-8, sorted object keys, compact separators, no nonfinite numbers); the implementation must publish cross-language golden fixtures before release, rather than letting each client invent its own encoding. Clients need not compute authoritative IDs. Sort payload files by path; maps are key-sorted; preserve arrays whose order has semantic meaning. Do not include timestamps, machine paths, transient handles or local certificate state in model.json. A separate raw `manifest_sha256` in the catalogue binds the exact sealed file bytes as stored, including formatting. Human reformatting is therefore an integrity change to a sealed file; importing equivalent authoring JSON is canonicalized before sealing.

Separate this content `package_id` from the opaque UID-owned `prepared_id` (`pkg_...`) returned by preparation. The handle identifies a prepared record whose access is checked against peer UID; it is not a portable identity or permission by itself. Registration consumes a prepared_id, and its receipt returns both the immutable package_id and model/artifact/execution IDs. Previously specified opaque `package_id` request fields in 0.4 are renamed to `prepared_id` by this storage revision to remove that ambiguity.

Certificates remain outside the portable manifest. Their content binds model/artifact/execution IDs and all relevant serving-manifest fields, local dependency digests, hardware identity, limits and validation evidence. Provenance-only package differences do not require a different execution identity; the catalogue may bind the same verified execution to multiple semantically/artifact-identical packages after checking those fields. Copying a bundle does not confer trust in a certificate from another installation. A bundle already compatible with the local runtime still requires local integrity/authority checks. Identical complete local evidence may be reused under explicit policy rather than rerunning an exporter unnecessarily.

## 5. Catalogue contract

[catalogue.schema.json](schemas/catalogue.schema.json) defines the disk snapshot's syntax, and [catalogue.json](examples/catalogue.json) shows an illustrative generation. Required top-level fields are `schema_version`, `generation`, `packages`, `models`, `names`, `executions` and `grants`.

- `packages` maps immutable package_id to model/artifact IDs and the raw manifest SHA-256. The directory is derived as `packages/<hex>/`; there is no caller-controlled path.
- `models` maps model_id to registered package IDs, embedding vector_space_id where relevant and operator lifecycle state (ACTIVE or REVOKED).
- `names` maps a readable alias to exact model_id/package_id and allowed scheduling defaults. Two names may refer to one package without copying its assets.
- `executions` maps execution_id to model/artifact identity, the list of compatible registered package IDs, immutable certificate reference and operator lifecycle state. Effective runnability is recomputed from evidence/dependency/resource state; it is not a permanent boolean copied from registration.
- `grants` contains protected caller UID/model access records. Ordinary manifest authors cannot set these. Grant changes require the same authorized publication transaction as before.

All references must resolve consistently within the same snapshot and to durable manifests/certificates. No duplicate/dangling/inconsistent identity bindings may be acknowledged as a successful commit. Name selection fixes both semantic model and concrete package; normal hardware selection uses eligible executions for that package. A request by model_id alone can consider compatible authorized package variants according to the declared selection policy and reports the actual package_id. Pins always retain the exact package/execution selected.

Catalogue JSON contains compact references, not copies of every manifest, network configuration or evidence payload. Proposed initial snapshot cap is 16 MiB, with 4096 packages/models/names/executions and 16384 grant entries, always subject to smaller policy bounds. A commit exceeding a bound fails before publication. API lists remain paged within their existing frame limits. This is a deliberately bounded local catalogue; changing the persistence backend later must preserve the same transactional/public API semantics.

The catalogue is not an alternate user-authored recipe. A manually dropped package or hand-edited catalogue never bypasses registration validation. Operators recover or import records through an explicit tool/API using the same consistency and authority checks.

## 6. Registering a prepared or hand-authored package

```sh
# Author model.json and place its referenced files in this local directory.
inference register --bundle ./my-model --name search

# Alternatively ask the daemon to construct that package first.
inference prepare ./source-directory --recipe recipe.json
inference register PREPARED_ID --name search
```

`--bundle` initially accepts an unpacked local directory with a model.json at its root. Archive extraction is not required and must not be guessed from an extension. The client opens the directory/files as its own UID, creates the generic inventory, and transfers the manifest plus named payload bytes through the durable asset API. It never hands the daemon a host directory path to open. The manifest is descriptive JSON and files are model data; repository code is not executed.

The new `packages.import` control method accepts the sealed source set and its manifest file ID, validates the staged package in bounded offline workers, performs required local compatibility checks, and returns a prepared_id plus immutable IDs. It does not assume daemon-generated provenance. Missing adapter/reference prerequisites produce explicit requirements without contacting a package manager. Original training/source weights are not a mandatory serving dependency when the installed procedure has sufficient accepted local compatibility evidence; independent reference requirements remain task/recipe-specific.

The CLI follows import with the same `registration.commit` used by hf-infget. No package manager-specific installation hook, catalogue editor or daemon callback is involved. The manifest author can customize supported declarative semantics; malformed or unsupported settings fail before publication.

## 7. Atomic publication and crash recovery

1. Receive assets under private staging and finish integrity/compatibility checks. A preparation job owns this state; no catalogue name points to it.
2. Write the fully resolved model.json and all payload files, flush file contents, and seal the complete directory into `packages/<package-digest>` by same-filesystem rename. Flush the parent directory. If that digest already exists, verify identity rather than overwrite it. Seal required certificate files likewise.
3. Under the single publisher/instance lock, recheck caller authority, the exact current name binding (model ID, package ID and defaults), certificate validity and all referenced durable objects. Record and flush commit intent with operation key, old/new generation and intended snapshot digest.
4. Write the entire new catalogue to a private file in the catalogue directory, flush it, atomically replace `catalogue.json`, and flush its parent directory. The snapshot includes the name, model/package/execution references and permitted caller grant together.
5. Install the validated generation in memory, persist the operation outcome and acknowledge REGISTERED. A transport failure after step 4 is an unknown client outcome recoverable through its durable key.

A crash before step 4 may leave an unregistered sealed package. It is retained by preparation/journal references or becomes eligible for garbage collection, never auto-registered by scanning. A crash after step 4 is reconciled against the actual catalogue generation/digest and durable commit intent; do not publish the name again under a new key or report cancellation if it committed. Multiple clients cannot interleave partial snapshots. A second daemon instance cannot acquire the same writable storage/ledger lock.

## 8. Startup, modification and failures

On startup, acquire the storage lock, read one complete catalogue snapshot, validate schema/references/authority and read/hash its referenced manifests/certificates. Payload integrity must be established before a worker uses bytes; implementations may defer full large-file hashing until load rather than eagerly reading every weight at startup. Any reuse of prior integrity evidence must prevent writable-byte substitution and document its threat model; modification times alone are not proof of unchanged content.

Missing/corrupt assets, unknown adapter versions and stale runtime evidence make the affected execution unavailable with specific diagnostics. They do not trigger a downloader, rewrite a manifest, silently substitute a different model or invalidate unrelated healthy models. A malformed initial catalogue fails closed with a recoverable service diagnostic; it is not replaced with an empty catalogue or an older snapshot automatically. During live reload, an invalid replacement retains the last validated in-memory generation and exposes a reload error, as in 0.3. Revocation/publication tools must wait for acknowledgement of the intended generation rather than treating an invalid replacement as applied.

Runtime readiness remains distinct from registration: JSON may describe a valid registered package whose current device is absent or whose serving dependency changed. Introspection exposes REGISTERED, REVALIDATION_REQUIRED, MISSING_ASSET, INTEGRITY_MISMATCH and unavailable device outcomes without claiming runnable status. Inference results include the actual package_id as well as model/artifact/execution IDs.

Editing a sealed model.json or replacing a weight invalidates its recorded hashes. Intentional changes are made in an authoring directory and submitted as a new package. Package identity changes with its resolved manifest; model/vector identity changes only when relevant semantics change. Existing pins and requests retain their immutable package references.

## 9. Retention, deletion, backup and migration

Unloading only releases residency references. It does not remove registration or disk files. Unregistering removes authorized name/catalogue references through a transaction. Garbage collection deletes a package only after no catalogue entries, execution/pin/job/preparation references or declared retention holds require it. Revoked entries must be explicitly retired before their retained artifacts are eligible. External vector bindings are never implicitly modified; an operator can retain model IDs required for future reproducibility.

Deduplication is optional. Any reflink or internal shared-object optimization must preserve logical package completeness, immutable bytes and correct reference accounting. Never hard-link a registered package to a writable importer cache. A portable export must materialize all listed bytes independently of storage internals.

Backups capture a consistent catalogue generation plus all referenced immutable manifests, payloads and certificates; protect that generation from garbage collection while copying. Journaled operation outcomes and protected policy need matched backup for recovery. Restore validates references and reevaluates machine-specific evidence. It does not restore old runtime handles or invoke an importer. Changing storage_root is an explicit stopped/controlled migration with locking and validation, not a background path rewrite.

The current 0.3 development candidate embeds substantial model metadata in one catalogue.json and uses scattered artifact directories. Migration extracts immutable per-package model.json files, copies/seals their bytes under the new root and replaces the catalogue with compact references only after verification. Preserve existing semantic/vector IDs and their legacy identity domains. Missing provenance is marked unknown; unavailable derivation evidence is not invented. Keep a matched old catalogue/runtime/config snapshot for rollback and preserve new artifacts separately.

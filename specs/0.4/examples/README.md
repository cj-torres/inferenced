# Authoring examples

These are syntax fixtures, not live requests or real model manifests. The SigLIP repository/revision identifies an existing development target, but **file sizes and handles in these examples are placeholders**. Production inventories must use actual pinned upstream metadata and daemon-verified bytes.

- [Source inventory](source-inventory.json): portable input. Split descriptors and files across the source creation/append/seal methods; do not send a multi-megabyte inventory as one frame.
- [Other package manager inventory](source-inventory-custom.json): an unknown provider namespace accepted by the same schema.
- [Offline local inventory](source-inventory-local.json): no HF origin or downloader is required.
- [Preparation request](preparation-request.json): contents of `packages.plan.params.request`; it chooses the scoring task and requests CPU/GPU checks without requiring both for this single user import.
- [Portable model.json](model-manifest.json): full illustrative encoder manifest, with fake model/network hashes and `example.*` recipe/processor IDs that are not installed adapters.
- [Compact catalogue.json](catalogue.json): a snapshot referencing that manifest; its package ID and manifest file hash are calculated from the example, but its model/execution/certificate IDs remain placeholders.
- [Registration commit](registration-commit.json): contents of `registration.commit.params`, after preparation has returned the real opaque prepared_id. The immutable package_id is a separate content digest. `expected_name_binding: null` means create a new binding, with identical existing binding handled idempotently under policy.

The schemas in [the schema directory](../schemas/source-inventory.schema.json) define syntax. Recipe field compatibility, source-key/file references, duplicate/normalized paths, canonical digest calculation, quotas, finite JSON numbers, authority and hardware validity require the semantic validators and tests in the specification. JSON Schema validation alone must not produce a compatibility certificate.

Run `python validate_spec.py` from [the specification directory](../README.md) with jsonschema installed to regenerate [the validation report](../validation.json). This script is documentation verification only and does not contact HF, run a model or change a daemon.

Provider revision strings are opaque to the daemon. HF commit pinning is a separate hf-infget responsibility and must be tested in that client; the core source schema deliberately has no HF-specific commit or repository rules. None of these provenance labels establishes publisher authenticity.

The storage examples demonstrate syntax and references, not real model files, locally valid certificates or a usable registration. The model.json example has no corresponding network payloads. A hand-authored manifest may omit computed IDs; sealed packages must include daemon-verified applicable IDs. See [the storage contract](../storage.md) for the distinction.

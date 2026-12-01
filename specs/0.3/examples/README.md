# Specification examples

These JSON files illustrate the proposed 0.3 interface. They are not executable registrations or evidence that the media models already work. The wire example's blob handle is deliberately illustrative and is not a live handle.

| File | Schema | Meaning |
|---|---|---|
| `add-search.json` | `model-recipe.schema.json` | HF-only automatic assembly with an explicitly pinned source. |
| `custom-search.json` | `model-recipe.schema.json` | Small semantic overlay; selected recipe must expose this field and registration creates a distinct variant. |
| `visual-local.json` | `local-request.schema.json` | One combined text/image embedding item; CLI uploads the local file. |
| `visual-wire.json` | `natural-request.schema.json` | Corresponding daemon payload using a UID-owned media handle. |
| `transcribe-local.json` | `local-request.schema.json` | Raw audio to transcription, including timestamps only if the model profile supports them. |
| `generate-local.json` | `local-request.schema.json` | Explicit visual-video use with bounded generation. Audio is not consumed by this request. |

Paths resolve relative to the request file. Referenced media are examples and are not distributed fixtures. Schema validation proves syntax; recipe matching, media ownership, temporal bounds, hardware capability and end-to-end model certification remain separate mandatory checks.

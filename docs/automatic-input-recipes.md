# Building text-input recipes from a verified checkpoint

`hf-infget build-recipe` reads a catalog model's pinned tokenizer and configuration files and prints the input recipe as JSON. It verifies each source file against the inventory for that exact revision. The command can run without a daemon, an ONNX session, or model weights.

```sh
hf-infget build-recipe minilm
hf-infget build-recipe multilingual-e5-small --source-dir /path/to/pinned/snapshot
```

The result identifies the model revision, recipe ID, tokenizer, logical network, output tensor, CPU target and source digests. Its `settings` object supplies the input limit, embedding dimension, pooling mode, query and document prefixes, and output normalization. On managed installation, `hf-infget install` reconstructs the settings and checks them against the daemon plan before preparation. The existing worker qualifies the actual tokenizer and model outputs during preparation. Additional checkpoints of the class reuse the installed text-embedding wheel.

## Supported layout

The `sentence-transformer.v1` family reads the ordered Transformer and Pooling modules and the optional Normalize stage from `modules.json`. The pooling configuration selects either attention-mask-weighted mean pooling or the first token (CLS). The transformer and pooling configs must agree on the output dimension. The sequence and tokenizer configs must accommodate the declared token limit. The parser supports the pinned WordPiece and Unigram tokenizer representations and requires right padding and truncation. [Sentence Transformers model format](https://sbert.net/docs/sentence_transformer/usage/custom_models.html)

The release includes 16 qualified checkpoints in this family. They cover the original MiniLM-L6, MPNet-base, two multilingual paraphrase models, the small, base and large English BGE v1.5 and multilingual E5 series, and GTE-small. E5's `query: ` and `passage: ` prefixes come from its reviewed retrieval policy. English BGE uses a query instruction. The two multilingual paraphrase checkpoints use an explicit L2-normalization override for the daemon's qualified unit-vector output. The additional native-certified checkpoints are all-MiniLM-L12-v2, E5-base-v2, multi-qa-MiniLM-L6-cos-v1 and the paraphrase MiniLM L3 and L6 models.

## Generate a new profile draft

`draft-embedding` generates the profile and catalog data for a compatible Hub snapshot with `onnx/model.onnx`. It downloads and checks the small model and tokenizer files and records the graph and native weight SHA-256s from the pinned inventory. For a new model, select the retrieval policy verified for its use. To see the output for a published catalog pin, use:

```sh
hf-infget draft-embedding sentence-transformers/all-MiniLM-L12-v2 \
  --revision a50ef00143b4d5391434df20ae11632588ac25be \
  --name all-minilm-l12-v2 --prompts plain --normalize-output
```

The draft can be tested using the included profile and shortcut in a development build. Add the generated metadata inventory and the independent CPU receipt to the released shortcut after local qualification succeeds.

## Extending the family

For another checkpoint using these stages and one of the existing retrieval policies:

1. Pin the Hub commit and qualify the CPU task against independent native vectors for queries and documents, batched and truncated input. Keep the output dimension, native comparison results, and asset digests with the release evidence.
2. Add the catalog shortcut with its repository, revision, task, recipe ID and text-embedding pack. Set `input_family.type` to `sentence-transformer.v1` and `input_family.prompts` to `plain`, `e5-retrieval` or `bge-retrieval`. If the publisher omits Normalize and the qualified output requires unit vectors, set `input_family.normalize_output` to true.
3. For a model in the ranked inventory, the compiler reads its release evidence there. For any other model, put the same information in `input_family.qualification`. Its `revision` is the exact pinned commit. Its `files` is an array of `[relative_name, bytes, digest]` for the metadata and tokenizer files listed above, including `config_sentence_transformers.json` when present. Use the Hub Git blob SHA-1 or LFS SHA-256. Its `cpu_receipt` records the qualified `recipe` ID, integer `dimension` and comparison evidence. This works offline and is independent of download rank.
4. Run `hf-infget build-recipe NAME --source-dir SNAPSHOT`. Copy the emitted `settings` object directly into the checkpoint’s entry in `system_inference/appliance/data/text-encoder-profiles.json`, alongside its source, configuration/layout fingerprints, processor, native weight and graph digests. Set `reference_prompt_policy` to the reviewed retrieval policy for the native check. The daemon constructs the recipe and dispatches the existing worker from this record.
5. Run the normal catalog installation against the packaged revision. It checks the generated settings against the daemon plan, then runs the reference, export and local qualification stages. A retry of a previous import checks the same immutable revision when planning resumes. An already prepared or registered import resumes from its saved state.

A checkpoint with custom modules, unsupported pooling, or an ambiguous prompt policy needs a dedicated implementation or additional qualification.

Two reviewed checkpoints can share an architecture configuration. Their recipe IDs select the intended profile, and preparation verifies its tokenizer, graph and weight identities.

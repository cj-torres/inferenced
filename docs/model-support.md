# Choosing an ONNX model and its dependencies

The supervisor and Python client can list models, manage packages and accept requests without model weights or a machine-learning framework. Install the runtime for the workload you intend to serve. A raw ONNX graph accepts named tensors. A natural-input recipe defines decoding, tokenization, graph inputs, outputs and how to check them against a source model.

| Workload | Recipe or interface | Scope |
| --- | --- | --- |
| A graph with known inputs and outputs | Raw tensor profile | Callers supply named tensors with the registered shapes and dtypes. The installation guide includes a generated example. |
| Rank text labels against an image, rank images against text, or embed either | `siglip2-pillow.v1` | Fixed-resolution `google/siglip2-base-patch16-224` export with the packaged tokenizer, RGB input and a 64-token text limit. CPU serving uses ONNX Runtime, NumPy, Pillow and Tokenizers. |
| Existing SigLIP packages with Torchvision preprocessing | `siglip2.v1` | Requires its original processor stack and a matching execution certificate. |
| Speech transcription | `whisper.v1` | Whisper large-v3-turbo encoder and decoder graphs. Audio decoding and feature extraction require their own worker dependencies. |
| Visual and text embeddings or greedy generation | `qwen3vl.v1` | Separate multi-graph exports for Qwen3-VL-Embedding-2B and Qwen3-VL-2B-Instruct. The recipe specifies the image, video and token limits. |
| English sentence similarity | `minilm-mean.v1` | all-MiniLM-L6-v2, 384 dimensions, attention-mask mean pooling and L2 normalization. Accepts up to 256 tokens. |
| English passage retrieval | `bge-cls.v1` | BGE-small-en-v1.5, 384 dimensions, first-token pooling and L2 normalization. Accepts up to 512 tokens including the query instruction. |

## Embed text on CPU

`hf-infget install minilm` and `hf-infget install bge-small` share one optional class wheel. Each checkpoint has its own recipe because pooling, maximum length and query handling affect every result. The class uses ONNX Runtime and Tokenizers for serving. PyTorch and Transformers run in the separate export and reference environment.

For MiniLM, the same text produces the same vector under either purpose. For BGE, use `--purpose query` for a search string and `--purpose document` for the passages you index. The worker prepends the upstream English retrieval instruction only for queries. Both recipes count special tokens toward the limit and truncate longer inputs on the right. The execution record reports which items were truncated. Use one model for both sides of a similarity search. [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [BGE model card](https://huggingface.co/BAAI/bge-small-en-v1.5)

Each pinned checkpoint was checked on seven groups of inputs totaling 16 vectors, including mixed-length batches, Unicode, both retrieval purposes and text at and beyond the length limit. Token IDs, attention masks and truncation flags matched the reference. The largest absolute coordinate difference between the CPU ONNX output and the native Transformers reference was 2.4 × 10⁻⁷ for MiniLM and 3.9 × 10⁻⁷ for BGE.

A clean daemon installation registered both models through `hf-infget` and returned query and document embeddings through `inference embed`. The second installation reused both worker environments. Its serving environment needed ONNX Runtime, NumPy and Tokenizers for inference.

## Score an image on CPU

With the optional catalog client installed, run `hf-infget install siglip2`. It provisions the class-specific workers, qualifies the pinned source and registers `siglip2-score`. See the [catalog setup](catalog.md) for source-checkout and GitHub Release installations. Each recipe wheel declares independent `serve` and `reference` extras. A manually configured worker requires the appropriate first-party wheel and its role dependencies. Legacy Torchvision SigLIP packages require an explicitly configured environment with the corresponding processor dependencies.

With the recipe environments installed and a local snapshot of the source checkpoint, prepare and register a scoring model. Replace `SOURCE_DIRECTORY` with the snapshot directory and `PREPARED_ID` with the returned handle.

```sh
inference prepare SOURCE_DIRECTORY --recipe siglip2-pillow.v1 --task scoring --target cpu
inference register PREPARED_ID --name siglip-score
inference score siglip-score --image ./photo.png --candidate 'a photograph of a cat' --candidate 'a photograph of a dog' --device cpu
```

The score array follows candidate order. The largest pairwise logit identifies the preferred label among those supplied. The caller controls the wording and set of labels. Image decoding applies EXIF orientation and composites transparency onto white, then resizes RGB pixels to 224 × 224 with bilinear interpolation. The tokenizer reads local assets and right-pads accepted inputs. Overlength text returns `TOKEN_LIMIT`.

New source preparations select the Pillow recipe by default. A Torchvision package retains its original recipe. Prepare again under the Pillow recipe to create a distinct model identity and device certificate. The two resize implementations can round individual pixels differently.

## Verification scope

The CPU qualification used the Google checkpoint at revision `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2` and the FP32 ONNX graph with SHA-256 `dcf851753eade897ecdbff27e5610b0255c746f1aeb24ad07c4ad3067d92fed5`. Eight image/text pairs across three fixture groups passed the token, pixel, embedding and logit checks against the offline source checkpoint. The serving processor also matched all tokens for seven text edge cases and every pixel from the upstream Pillow backend for five seeded RGB images at different resolutions. A fresh network-isolated worker ranked red, blue and green image fixtures against three captions. The matching color ranked first in all three cases and the largest absolute difference across the nine logits was 0.000021. The installed daemon returned the same nine scores after registration over its Unix socket. These cases check implementation fidelity. Accuracy on an application's images depends on its labels and data.

This qualification used CPU ONNX Runtime 1.32.0, NumPy 2.5.5, Pillow 12.3.0 and Tokenizers 0.23.3. The graph checker, source weights and reference frameworks are required during preparation. The vision worker loads the exported graph and processor assets from the sealed package. For the model's intended tasks and training details, see the [Google model card](https://huggingface.co/google/siglip2-base-patch16-224). For the underlying execution API, see the [ONNX Runtime Python guide](https://onnxruntime.ai/docs/get-started/with-python.html).

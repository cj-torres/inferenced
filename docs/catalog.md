# Install a model and its recipe

`hf-infget catalog` lists model IDs, aliases, immutable Hugging Face revisions, recipe packs and targets. This command reads the catalog shipped with the client and works offline. The 0.4.2rc6 shortcuts target CPU.

The following shortcuts illustrate the available tasks. The full dated inventory lists the installed names and exact source revisions. [Top-100 coverage](hub-top-100.md)

| Shortcut | Full ID and revision | Registered name | Recipe |
| --- | --- | --- | --- |
| `qwen` or `qwen3-vl-2b` | [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203) | `qwen3-vl-2b-instruct` | `qwen3vl.v1`, bounded greedy generation |
| `siglip2` | [google/siglip2-base-patch16-224](https://huggingface.co/google/siglip2-base-patch16-224/tree/75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2) | `siglip2-score` | `siglip2-pillow.v1`, image–text scoring |
| `whisper` or `whisper-turbo` | [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo/tree/41f01f3fe87f28c78e2fbf8b568835947dd65ed9) | `whisper-large-v3-turbo` | `whisper.v1`, speech transcription |
| `minilm` or `all-minilm-l6-v2` | [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) | `all-minilm-l6-v2` | `minilm-mean.v1`, normalized mean-pooled embedding |
| `bge-small` or `bge-small-en-v1.5` | [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a) | `bge-small-en-v1.5` | `bge-cls.v1`, normalized first-token embedding |

`hf-infget top --limit 10` reads the live Hub ranking and labels each repository as an exact catalog revision, another revision of a catalog repository, or unqualified. It only needs the downloader and a network connection. [Top-100 snapshot](hub-top-100.md)

## Use the shortcuts

Start the [per-user service](inferenced-0.4.md) and install the matching optional `hf-infget` wheel alongside its client SDK. These commands use the wheels from a published release.

```sh
hf-infget catalog
hf-infget install qwen
inference generate qwen3-vl-2b-instruct --text 'What is two plus two?' --device cpu --max-new-tokens 8

hf-infget install siglip2
inference score siglip2-score --image photo.png --candidate 'a cat' --candidate 'a dog' --device cpu

hf-infget install ms-marco-reranker
inference score ms-marco-minilm-l6 --text 'Where is Kyoto?' --candidate 'Kyoto is in Japan.' --candidate 'Saturn has rings.' --device cpu

hf-infget install minilm
hf-infget install bge-small
inference embed bge-small-en-v1.5 --text 'Where can I find a local model?' --purpose query --device cpu
```

When working from a checkout or a private release, supply local release wheels. A checkout can build the wheels below. Building the small Python wheels requires no model weights.

```sh
python -m pip wheel --no-deps -w wheelhouse packages/inferenced-recipe-*/
hf-infget install qwen --wheelhouse "$PWD/wheelhouse"
```

You can also set `INFERENCED_WHEELHOUSE`. The installer looks for the exact first-party wheel there and offers the directory to pip for third-party dependencies. With `PIP_NO_INDEX=1`, the directory must contain the entire dependency closure, including the compatible CPU PyTorch wheels. The model importer still needs Hugging Face inventory access for a catalog install. Its model cache can supply already downloaded, matching weights. Use an authorized local bundle for a fully offline model source.

## What happens on the first installation

1. The client resolves the alias to a reviewed catalog entry and confirms that the daemon supports this release and target.
2. It fetches the selected first-party recipe wheel from the matching GitHub Release and checks the release asset's SHA-256, or uses the local wheel you selected. It installs that wheel and its dependencies in two private environments under `${XDG_DATA_HOME:-$HOME/.local/share}/inferenced/recipes/v0.4.2rc6/<pack>/`. The `serve` environment runs inference. The `reference` environment exports the checkpoint and supplies independent comparison outputs.
3. The daemon detects the completed installation without restarting. The client resolves the pinned Hugging Face inventory and transfers only the files the daemon requests. The daemon exports to ONNX, qualifies the result on CPU and publishes the local model name.

Further models of the same class reuse the environments. The Systran Faster Whisper shortcut reuses the Whisper wheel with its own CTranslate2 reference extra. GTE multilingual uses a separate reference environment for its newer Transformers version and reuses the text recipe wheel. Each software release gets its own default directory, so an upgrade can build its workers while retaining the previous version. The base service stays small. SigLIP2 serving uses NumPy, ONNX Runtime, Pillow and Tokenizers. The current Qwen3-VL processor also uses CPU PyTorch, Torchvision and Transformers for its inputs. ONNX Runtime executes Qwen's learned networks. Install FFmpeg and ffprobe on the host for the Qwen video path and its qualification fixtures.

The pinned Qwen source assets total about 4.27 GB. The SigLIP2 source checkpoint is about 1.50 GB. Allow additional disk space for workers, imported source, exported graphs and the sealed model. The Qwen recipe budgets 18 GiB of worker RAM. It accepts up to 1,024 input tokens, up to 128 generated tokens and four sampled video frames. The `qwen` shortcut identifies this particular model. Tool calling and other Qwen architectures need their own qualification.

## Recovery and custom installations

Use the reported import ID with `hf-infget status IMPORT_ID` or `hf-infget resume IMPORT_ID`. To correct the source of recipe wheels after a failed install, pass `--wheelhouse DIRECTORY` to `resume`. Installation is locked per class. The daemon accepts the pack only after both environments pass their checks. If an existing model name is already bound to a different package, registration reports a conflict.

If the operator sets a custom `recipe_root` in the local service configuration, pass that same absolute directory to `install --recipe-root DIRECTORY`. The standard per-user setup uses the same account and default directory for the downloader and service. Explicitly configured worker environments remain available for operators who manage them directly. After upgrading from a release with built-in recipe implementations, install the matching recipe wheel in those explicit worker environments and revalidate existing packages where requested.

## Add a model shortcut

If a checkpoint already fits a class, verify its immutable upstream revision through that class and add a row to `packages/hf-infget/hf_infget/catalog.json`. An alias in that row can share its pack with other entries. An architecture with different preprocessing, graph topology or decoding needs its own implementation and qualification. GitHub hosts the software and catalog. Hugging Face serves the model files. [GitHub Releases](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases)

# Coverage of the most-downloaded Hugging Face models

At 07:15 UTC on December 1, 2026, two of the ten most-downloaded public model repositories matched a shortcut in the 0.4.2rc3 catalog at the exact revision shown below. Both use the same optional text embedding wheel. The previous catalog had zero exact matches in this snapshot.

The ranking uses the Hub's trailing 30-day download count across all tasks and libraries. Hugging Face counts requests to designated files according to each library's rules. Multiple requests can come from one user. Rankings and repository heads change over time. [Live rankings](https://huggingface.co/models?sort=downloads) · [Hub counting methodology](https://huggingface.co/docs/hub/models-download-stats)

| Rank | Repository at observed revision | 30-day downloads | inferenced coverage or work needed |
| ---: | --- | ---: | --- |
| 1 | [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) | 158,752,466 | CPU catalog shortcut `minilm`. Normalized mean-pooled embeddings. |
| 2 | [argmaxinc/whisperkit-coreml](https://huggingface.co/argmaxinc/whisperkit-coreml/tree/0f63a7800b00dd0226abd051b906c246e1907482) | 107,696,962 | Core ML WhisperKit artifacts. The existing Whisper recipe qualifies a different source checkpoint and export. |
| 3 | [autogluon/chronos-2](https://huggingface.co/autogluon/chronos-2/tree/60088152a34e242427b44c3100014473a0157d53) | 72,600,589 | Needs a time-series input contract and reference forecasts across prediction horizons. |
| 4 | [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a) | 52,221,388 | Next candidate. A cross-encoder scores a query and passage together. Qualify score parity and candidate ordering. |
| 5 | [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a) | 42,139,523 | CPU catalog shortcut `bge-small`. Normalized first-token embeddings with a retrieval query instruction. |
| 6 | [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3/tree/5617a9f61b028005a4858fdac845db406aefb181) | 37,143,960 | Multi-function retrieval encoder. Define and qualify dense, sparse or multi-vector output explicitly. |
| 7 | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/4b53a35191437de05370da548e59aeabe2a5a09a) | 33,366,602 | ComfyUI diffusion weights. Identify the required pipeline components and qualify the complete export. |
| 8 | [google-bert/bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594) | 32,420,306 | Masked-language model. Needs a mask-position input policy and token prediction output. |
| 9 | [openai-community/gpt2](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e) | 30,356,318 | Autoregressive text generation. Needs a GPT-2 tokenizer, decoder export and generation checks. |
| 10 | [sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42) | 24,410,830 | Mean-pooling candidate. Verify the multilingual tokenizer, maximum length and output normalization on multilingual examples. |

## Repeat the survey

Run `hf-infget top --limit 10` from the optional downloader. Change the limit to survey a different number of models. The JSON includes the observation time, repository, exact revision, download count, task tag when available, and catalog match. `hf-infget catalog` lists all pinned shortcuts offline. [Installation and catalog](catalog.md)

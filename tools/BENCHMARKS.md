# Embedding benchmarks

[Embedding benchmarks](../.github/workflows/benchmarks.yml) runs on pushes, pull requests and manual dispatches. The job runs MiniLM-L6-v2 and BGE-small-en-v1.5 on one and two logical CPUs on the same standard Ubuntu runner. It also checks that the broker's affine fixture produces usable placement measurements and rejects a stale execution ID.

Open the workflow summary for timings. Download the `embedding-benchmarks` artifact within 14 days for raw samples. The job fails on integrity, placement, timing, embedding or retrieval errors. Shared runner load varies, so there is no speed threshold. Keep the workflow's two companion repository revisions fixed when comparing InferenceD changes.

## Reproduce locally

Use a fresh Linux Python 3.12 virtual environment at the InferenceD source root. The first run needs about 225 MB of public model files. HF InfGet verifies the pinned Git blob and ONNX checksums on every run, including cache hits. Temporary catalogs and worker files are removed on exit.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install . ./packages/inference-client ./packages/hf-infget \
  './packages/inferenced-recipe-text-embedding[serve]' 'pytest==8.4.2'
.venv/bin/python -I -m pytest -q tools/test_benchmark_embeddings.py
.venv/bin/python -I tools/benchmark_embeddings.py --threads 1 --output cpu-1.json
HF_HUB_OFFLINE=1 .venv/bin/python -I tools/benchmark_embeddings.py --threads 2 --output cpu-2.json
```

For the search checks, place the two client repositories under a common parent and add `--clients /path/to/parent` to both commands. The expected files are `semantic-engine/semantic_engine/semantic_index.py` and `ridulian/index_folder.py`. Use trusted sources because the benchmark imports both. To match CI, use the exact commits from the workflow.

On a disposable VM, run the same commands with 2 vCPUs and 4 GiB, then 4 vCPUs and 8 GiB. To run without a network, preinstall the wheels and copy the Hugging Face Hub cache with symlinks intact. Set `HF_HUB_CACHE` to that directory and `HF_HUB_OFFLINE=1`. Keep the thread count fixed to isolate RAM changes. The thread setting restricts affinity and ONNX intra-op threads. It does not impose a RAM limit.

## NVIDIA machines

Use a separate environment with an appropriate NVIDIA driver, CUDA 13 and cuDNN 9. Install only the GPU distribution of ONNX Runtime. For example, on a host with the CUDA libraries in its library path, use the following commands.

```sh
python3 -m venv /tmp/embedding-gpu
/tmp/embedding-gpu/bin/python -m pip install . ./packages/inference-client ./packages/hf-infget \
  ./packages/inferenced-recipe-text-embedding 'numpy>=1.26,<3' 'onnx==1.19.0' \
  'tokenizers==0.22.2' 'onnxruntime-gpu==1.29.0'
/tmp/embedding-gpu/bin/python -I tools/benchmark_embeddings.py --threads 2 --gpu-count 1 --output gpu.json
```

For a four-card machine use `--gpu-count 4`. Start with unmasked CUDA devices. InferenceD must discover exactly the requested number through `/usr/bin/nvidia-smi`. The command orders visible devices by UUID in inventory order, checks the runtime device index and requires graph trace evidence of CUDA execution. The report records CPU graph nodes as well. It tests each card sequentially. Concurrent scheduling and splitting one model across cards require separate tests.

The same worker command can run inside an optional GPU container such as a [Modal GPU shell](https://modal.com/docs/cli/latest/shell) if these driver and inventory checks work there. Use a trusted checkout and an image with Python 3.12 and compatible CUDA libraries. The standard workflow uses no GPU credentials or paid runners.

## Interpreting the results

- Load measures creation of a fresh worker pipeline including the tokenizer and ONNX session. The filesystem may already be warm. Downloads, checksums and warm-up queries are excluded.
- Each case warms up before 20 timed repetitions by default. `--repetitions` accepts 4 to 500. Query latency uses one text. Document throughput uses batches of four. The p95 is the nearest rank and throughput divides total items by total elapsed time. Worker-reported durations are recorded separately from wall time.
- The worker must produce finite, normalized 384-dimensional vectors, stable results and the correct nearest neighbor for each of four distinct questions. The benchmark IDs identify these local trials only. No model is registered or certified for production.
- With clients enabled, Ridulian discovers four synthetic files and skips a symlink and an archive. Semantic Engine indexes their text in temporary SQLite storage, verifies reuse on a second pass and answers rotating queries. Search includes query embedding and lookup. This exercises the in-process worker and client libraries. It excludes daemon IPC, systemd, Qdrant and the GTK/Nemo interface.

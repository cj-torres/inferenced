"""Measure installed InferenceD workers and optional search clients on synthetic data."""
import argparse
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnxruntime as ort

from hf_infget import builds
from system_inference.appliance import pipelines
from system_inference.appliance.media import Context
from system_inference.appliance.recipes import RECIPES
from system_inference.hardware import discover

MODELS = {
    "sentence-transformers/all-MiniLM-L6-v2": "minilm-mean",
    "BAAI/bge-small-en-v1.5": "bge-cls",
}
# One known answer per query, in the same order.
DOCUMENTS = [
    "A baker kneads sourdough bread and bakes it in a hot oven.",
    "Astronomers use a telescope to observe the moons of Jupiter.",
    "A mechanic replaces worn brake pads on a car.",
    "Honeybees gather nectar from flowers and make honey.",
]
QUERIES = ["How do I bake bread?", "Which planet has moons visible through a telescope?",
           "How do I repair car brakes?", "Where do bees get nectar?"]


def timed(operation):
    started = time.perf_counter_ns()
    result = operation()
    duration = (time.perf_counter_ns() - started) / 1e6
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid benchmark duration")
    return result, duration


def summarize(samples, items):
    if not samples or any(not math.isfinite(ms) or ms <= 0 for ms in samples):
        raise ValueError("Missing or invalid timing samples")
    return {"samples_ms": samples, "median_ms": statistics.median(samples),
            "p95_ms": sorted(samples)[math.ceil(0.95 * len(samples)) - 1],
            "items_per_second": items * len(samples) * 1000 / sum(samples)}


def validate(result, count, execution, model_id):
    receipt = result["receipt"]
    placement = receipt["effective_placement"]["model"]
    if (receipt["model_id"] != model_id or receipt["execution_id"] != execution["execution_id"]
            or receipt["placement"] != execution["device"]["type"]
            or placement["provider"] != execution["provider"] or placement["verified"] is not True):
        raise ValueError("Incorrect model or execution placement")
    if not math.isfinite(receipt["total_ms"]) or receipt["total_ms"] <= 0:
        raise ValueError("Invalid worker duration")
    vectors = np.asarray(result["vectors"])
    if (result["dimension"] != 384 or vectors.shape != (count, 384)
            or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)):
        raise ValueError("Invalid sentence embeddings")
    return vectors


class Encoder:
    """Use the same installed tokenizer, pooling and ONNX backend as the worker."""

    def __init__(self, row, root, device, threads):
        kind = MODELS[row["repository"]]
        settings = RECIPES[kind]["settings"]
        identity = row["repository"] + "@" + row["revision"]
        self.profile = {"model_id": identity, "vector_space_id": identity, "dimension": 384}
        self.max_tokens = settings["max_input_tokens"]
        model = {**self.profile, "artifact_path": root, "recipe": kind + ".v1",
                 "contract": {"settings": settings}, "networks": {"model": "onnx/model.onnx"}}
        self.execution = {
            "execution_id": f"benchmark:{identity}:{device.kind}:{device.index}:{threads}",
            "provider": device.provider, "device": {"type": device.kind},
            "provider_options": {"device_id": device.index} if device.kind == "gpu" else {},
            "cpu_graph_fallback": "allow" if device.kind == "gpu" else "deny",
            "intra_op_threads": threads, "inter_op_threads": 1, "graph_optimization": "ORT_ENABLE_ALL",
        }
        self.pipeline = pipelines.create(model, self.execution)
        if device.kind == "gpu":
            session = self.pipeline.sessions["model"].session
            options = session.get_provider_options()[device.provider]
            if int(options["device_id"]) != device.index:
                raise ValueError("CUDA session opened on the wrong GPU")

    def count_tokens(self, text):
        tokens = self.pipeline.tokenizer.encode(text)
        return len(tokens.ids) + sum(len(part.ids) for part in tokens.overflowing)

    def run(self, texts, purpose):
        items = [{"parts": [{"type": "text", "text": text}]} for text in texts]
        request = {"task": "embedding", "input": {"items": items}, "options": {"purpose": purpose}}
        return self.pipeline.infer(request, {}, Context(time.monotonic() + 60))

    def check(self, result, count):
        return validate(result, count, self.execution, self.profile["model_id"])

    def embed(self, texts, purpose):
        return self.check(self.run(texts, purpose), len(texts)).tolist()


def measure(encoder, repetitions):
    # Verification also ends GPU placement profiling before timed repetitions.
    documents = encoder.embed(DOCUMENTS, "document")
    queries = encoder.embed(QUERIES, "query")
    scores = np.asarray(queries) @ np.asarray(documents).T
    if not np.all(scores.diagonal() > np.where(np.eye(len(scores)), -np.inf, scores).max(axis=1)):
        raise ValueError("Unexpected nearest document")
    report = {}
    for purpose, texts, expected in (("query", QUERIES[:1], queries[:1]),
                                     ("document", DOCUMENTS, documents)):
        encoder.embed(texts, purpose)
        samples = []
        worker_times = []
        for _ in range(repetitions):
            result, ms = timed(lambda: encoder.run(texts, purpose))
            observed = encoder.check(result, len(texts))
            np.testing.assert_allclose(observed, expected, rtol=1e-3, atol=1e-4)
            samples.append(ms)
            worker_times.append(result["receipt"]["total_ms"])
        report[purpose] = {**summarize(samples, len(texts)), "batch": len(texts),
                           "worker_ms": worker_times}
    report["placement"] = result["receipt"]["effective_placement"]["model"]
    return report


def search_clients(encoder, root, repetitions):
    from ridulian.index_folder import Scan, discover as scan
    from semantic_engine.semantic_index import TARGET_TOKENS, embedding_profile, ingest
    from semantic_engine.semantic_store import SemanticStore, initialize_database

    folder = root / "documents"
    folder.mkdir()
    paths = [folder / f"{i}.txt" for i in range(len(DOCUMENTS))]
    for path, text in zip(paths, DOCUMENTS, strict=True):
        path.write_text(text)
    (folder / "link.txt").symlink_to(paths[0])
    (folder / "skip.zip").write_bytes(b"")
    state = Scan()
    found, scan_ms = timed(lambda: sorted(scan(folder, state)))
    if found != paths or state.failed or state.limited:
        raise ValueError("Ridulian discovery changed the test corpus")
    db = root / "catalog.sqlite"
    initialize_database(db)
    profile = embedding_profile(encoder, min(TARGET_TOKENS, encoder.max_tokens))
    with SemanticStore(db) as store:
        def index():
            return [ingest(store, path, encoder, tags=[], passage_tags=[], ocr_language="eng",
                           if_changed=True) for path in found]

        first, ingest_ms = timed(index)
        second, refresh_ms = timed(index)
        if (not all(len(row["passages"]) == 1 for row in first)
                or not all(row.get("unchanged") for row in second)):
            raise ValueError("Unexpected index or unchanged-file result")

        def query(text):
            return store.search(encoder.embed([text], "query")[0], profile, 1, [])

        samples = []
        for i in range(repetitions):
            n = i % len(QUERIES)
            hits, ms = timed(lambda: query(QUERIES[n]))
            if len(hits) != 1 or hits[0]["path"] != str(paths[n]):
                raise ValueError("Wrong document returned by Semantic Engine")
            samples.append(ms)
    return {"documents": len(paths), "discovery_ms": scan_ms, "ingest_ms": ingest_ms,
            "unchanged_ms": refresh_ms, "search": summarize(samples, 1)}


def targets(devices, gpu_count):
    kind = "gpu" if gpu_count else "cpu"
    selected = [d for d in devices if d.kind == kind and d.accessible]
    expected = gpu_count or 1
    if (len(selected) != expected or len({d.id for d in selected}) != expected
            or len({d.index for d in selected}) != expected):
        raise ValueError(f"Expected {expected} distinct accessible {kind} devices")
    if gpu_count and os.environ.get("CUDA_VISIBLE_DEVICES") is not None:
        raise ValueError("Run with unmasked CUDA indices to match the device inventory")
    if gpu_count and sorted(d.index for d in selected) != list(range(expected)):
        raise ValueError("Expected contiguous GPU indices")
    return sorted(selected, key=lambda device: device.index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clients", type=Path, help="parent of semantic-engine/ and ridulian/ checkouts")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--gpu-count", type=int, default=0, help="require and measure every visible GPU")
    args = parser.parse_args()
    cpus = sorted(os.sched_getaffinity(0))
    if not 1 <= args.threads <= len(cpus) or not 4 <= args.repetitions <= 500 or args.gpu_count < 0:
        parser.error("Choose available CPU threads, 4-500 repetitions and a nonnegative GPU count")
    os.sched_setaffinity(0, cpus[:args.threads])
    if args.clients:
        sys.path[:0] = [str(args.clients.resolve()), str(args.clients.resolve() / "semantic-engine")]
    devices = discover()
    selected = targets(devices, args.gpu_count)
    if args.gpu_count:
        # CUDA ordinals can differ from nvidia-smi indices on heterogeneous hosts.
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(d.id for d in selected)
    report = {"schema": 1, "threads": args.threads, "repetitions": args.repetitions,
              "cpu": next(d.model for d in devices if d.kind == "cpu"),
              "host_ram_bytes": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
              "python": platform.python_version(), "onnxruntime": ort.__version__, "results": []}
    for name in MODELS:
        row = builds.select_model(builds.snapshot()["models"], name)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            row["build"]["files"] = [f for f in row["build"]["files"]
                                     if f[0] in ("onnx/model.onnx", "tokenizer.json", "tokenizer_config.json")]
            builds.fetch_assets(row, root, None, token=False)
            for device in selected:
                encoder, load_ms = timed(lambda: Encoder(row, root, device, args.threads))
                result = {"model": name, "revision": row["revision"], "load_ms": load_ms,
                          "device": device.model, "index": device.index, "driver": device.driver,
                          "vram_bytes": device.memory_total, **measure(encoder, args.repetitions)}
                if args.clients:
                    with TemporaryDirectory() as catalog:
                        result["clients"] = search_clients(encoder, Path(catalog), args.repetitions)
                report["results"].append(result)
                print(f'{name} on {device.kind} {device.index}: query p95 {result["query"]["p95_ms"]:.2f} ms, '
                      f'{result["document"]["items_per_second"]:.1f} documents/s')
                del encoder
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as out:
            print(f"### Worker benchmark with {args.threads} CPU thread(s)\n", file=out)
            print("| Model | Device | Load ms | Query p95 ms | Documents/s | Search p95 ms |", file=out)
            print("|---|---|---:|---:|---:|---:|", file=out)
            for row in report["results"]:
                search = f'{row["clients"]["search"]["p95_ms"]:.2f}' if "clients" in row else "–"
                print(f'| {row["model"]} | {row["placement"]["provider"]} | {row["load_ms"]:.2f} | '
                      f'{row["query"]["p95_ms"]:.2f} | {row["document"]["items_per_second"]:.1f} | '
                      f'{search} |', file=out)
            print(file=out)


if __name__ == "__main__":
    main()

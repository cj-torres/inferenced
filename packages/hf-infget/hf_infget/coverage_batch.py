"""Run the shared portable build workflow in rank order and resume successful artifacts."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

from inference_client import Fault
from .builds import build, build_coverage
from .coverage import pin, plan_model, survey_rows

NEW_CANDIDATES = ("native_candidate", "published_candidate")


def ordered_candidates(rows, route, after, count):
    selected = []
    for row in rows:
        if row["rank"] <= after or row["coverage"] not in NEW_CANDIDATES:
            continue
        if route == "native" and not row["native_family"]:
            continue
        if route == "published" and not row["graph"]:
            continue
        selected.append(row)
        if len(selected) == count:
            break
    return selected


def build_batch(survey, directory, python, *, route, after, count, workers, max_bytes, cache_dir):
    from httpx import HTTPError

    rows = ordered_candidates(survey_rows(survey), route, after, count)
    target = Path(directory).absolute()
    target.mkdir(parents=True, exist_ok=True)

    def qualify(row):
        selection = {key: row[key] for key in ("rank", "repository", "revision")}
        pin(row["repository"], row["revision"])
        # A cohort rank alone can be reused for a different checkpoint.
        output = target / f"{row['rank']:05d}-{row['revision']}"
        try:
            if not output.exists():
                plan = plan_model(row["repository"], row["revision"], route=route, graph=None, max_bytes=max_bytes)
                build(plan, output, python, cache_dir)
            report = json.loads((output / "build-receipt.json").read_text())
            if (report["repository"], report["revision"]) != (row["repository"], row["revision"]):
                raise Fault("INTEGRITY_MISMATCH", "Existing receipt belongs to a different model pin")
            wanted = {"native": "transformers-forward", "published": "published-onnx"}.get(route)
            if wanted and report["method"] != wanted:
                raise Fault("PROFILE_MISMATCH", "Existing artifact uses another build route; choose another output directory")
            graphs = report["graphs"]
            if not graphs or any(not (output / graph).is_file() for graph in graphs):
                raise Fault("NEEDS_ASSETS", "The build receipt has no complete output graph set")
            status = build_coverage(report)
            result = {**selection, "status": status, "artifact": str(output), "broker_bundle": bool(report.get("broker_bundle"))}
        except Fault as error:
            result = {**selection, "status": "failed", "error": error.public()}
        except (OSError, HTTPError, ValueError, KeyError) as error:
            result = {**selection, "status": "failed", "error": {"code": type(error).__name__}}
        print(f"rank {row['rank']} {row['repository']}: {result['status']}", file=sys.stderr, flush=True)
        return result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(qualify, rows))
    return {"route": route, "after": after, "selected": len(rows), "results": results,
            "counts": dict(Counter(row["status"] for row in results))}

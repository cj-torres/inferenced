"""Discover reusable ONNX build routes from public, revision-bound Hub metadata."""
from collections import Counter
from datetime import UTC, datetime
import json
from pathlib import Path
import re

from inference_client import Fault

# Each architecture below has a single forward pass with a stable public output.
TEXT_ENCODERS = ("Bert", "Roberta", "DistilBert", "XLMRoberta", "MPNet",
                 "Albert", "Electra", "ModernBert", "DebertaV2")
NATIVE_FAMILIES = {
    **{model + "ForSequenceClassification": "sequence-classification" for model in TEXT_ENCODERS},
    **{model + "ForTokenClassification": "token-classification" for model in TEXT_ENCODERS},
    **{model + "ForQuestionAnswering": "extractive-qa" for model in TEXT_ENCODERS},
    **{model + "Model": "text-encoder" for model in TEXT_ENCODERS},
    **{model + "ForImageClassification": "image-classification"
       for model in ("ViT", "DeiT", "ConvNext", "ResNet")},
    "Wav2Vec2ForCTC": "ctc-logits",
}
NATIVE_PARAMETER_LIMIT = 400_000_000
REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)?")
REVISION = re.compile(r"[0-9a-f]{40}")
ONNX_PREFERRED = ("onnx/model.onnx", "model.onnx", "onnx/model_quantized.onnx", "model_quantized.onnx",
                  "onnx/model_int8.onnx", "model_int8.onnx", "onnx/model_q4.onnx", "model_q4.onnx",
                  "onnx/model_qint8_avx512_vnni.onnx", "onnx/model_quint8_avx2.onnx",
                  "encoder_model.onnx", "onnx/encoder_model.onnx", "decoder_model_merged.onnx",
                  "onnx/decoder_model_merged.onnx")
MODEL_ASSETS = {
    "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "vocab.txt", "vocab.json", "merges.txt", "added_tokens.json",
    "spiece.model", "sentencepiece.bpe.model", "tokenizer.model", "preprocessor_config.json",
    "feature_extractor_config.json", "processor_config.json",
}


def path_key(path):
    if (not isinstance(path, str) or not path or "\\" in path or "\x00" in path
            or path.startswith("/") or any(part in ("", ".", "..") for part in path.split("/"))
            or len(path.encode("utf-8")) > 512):
        raise Fault("INTEGRITY_MISMATCH", "Invalid relative Hub asset path")
    return path


def onnx_paths(paths):
    return sorted(path_key(p) for p in paths if p.endswith(".onnx"))


def graph_choices(graphs):
    if len(graphs) == 1:
        return list(graphs)
    return [path for path in ONNX_PREFERRED if path in graphs]


def preferred_graph(graphs):
    choices = graph_choices(graphs)
    return choices[0] if choices else None


def default_graph(api, repository, revision, paths, budget):
    choices = graph_choices(onnx_paths(paths))
    if len(choices) < 2:
        return choices[0] if choices else None
    # Include conventional sidecar names in the size estimate. The offline
    # inspection stage will discover the exact references before downloading.
    estimates = {path: {path} | {path + suffix for suffix in (".data", "_data", ".weights")} & paths
                 for path in choices}
    if "config.json" in paths:
        for assets in estimates.values():
            assets.add("config.json")
    wanted = set().union(*estimates.values())
    records = api.get_paths_info(repository, sorted(wanted), revision=revision, token=False)
    sizes = {item.path: item.size for item in records if type(getattr(item, "size", None)) is int}
    for path in choices:
        if sum(sizes.get(asset, budget + 1) for asset in estimates[path]) <= budget:
            return path
    raise Fault("INPUT_LIMIT", "No conventional ONNX graph fits the download budget")


def native_family(architecture, paths, params):
    family = NATIVE_FAMILIES.get(architecture)
    if family is None or not {"config.json", "model.safetensors"} <= paths:
        return None
    if params is not None and (type(params) is not int or not 1 <= params <= NATIVE_PARAMETER_LIMIT):
        return None
    if family in ("image-classification", "ctc-logits"):
        return family if "preprocessor_config.json" in paths else None
    return family if "tokenizer.json" in paths else None


def pin(repository, revision):
    if not isinstance(repository, str) or not REPO.fullmatch(repository):
        raise Fault("PROTOCOL_ERROR", "Expected a Hugging Face repository ID")
    if not isinstance(revision, str) or not REVISION.fullmatch(revision):
        raise Fault("PROTOCOL_ERROR", "Supply a full Hugging Face commit SHA")


def model_architecture(info):
    architectures = (info.config or {}).get("architectures")
    if isinstance(architectures, list) and len(architectures) == 1 and isinstance(architectures[0], str):
        return architectures[0]
    return None


def to_row(model, rank, evidence):
    inventory = {s.rfilename for s in model.siblings or ()}
    graphs = onnx_paths(inventory)
    architecture = model_architecture(model)
    params = model.safetensors.total if model.safetensors else None
    gated = bool(model.gated)
    family = None if gated else native_family(architecture, inventory, params)
    preferred = preferred_graph(graphs) if not gated else None
    return {"rank": rank, "repository": model.id, "revision": model.sha, "downloads": model.downloads,
            "task": model.pipeline_tag, "architecture": architecture, "gated": gated,
            "parameters": params, "onnx_files": len(graphs), "graph": preferred,
            "native_family": family,
            "graph_component_only": preferred is not None and Path(preferred).stem.startswith(("encoder_model", "decoder_model")),
            "coverage": evidence.get((model.id, model.sha)) or (
                "gated" if gated else "native_candidate" if family else "published_candidate" if preferred
                else "select_graph" if graphs else "needs_adapter_or_assets")}


def survey(limit, catalog, *, onnx_tag=False):
    from .builds import coverage_level, snapshot
    from .top import ranked_hub_models, select_ranked

    if type(limit) is not int or not 1 <= limit <= 10000:
        raise Fault("PROTOCOL_ERROR", "Survey --limit must be between 1 and 10000")
    before = datetime.now(UTC).isoformat(timespec="seconds")
    evidence = {(row["repository"], row["revision"]): coverage_level(row) for row in snapshot()["models"]
                if row.get("verification")}
    for entry in catalog:
        evidence[entry["repository"], entry["revision"]] = "daemon_shortcut"
    fields = ["gated", "siblings", "safetensors", "config"]
    models = select_ranked(ranked_hub_models(extra_fields=fields, model_filter="onnx" if onnx_tag else None), limit)
    rows = [to_row(model, rank, evidence) for rank, model in enumerate(models, 1)]
    return {"schema_version": 1, "started_at_utc": before,
            "observed_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "source": "https://huggingface.co/models?sort=downloads" + ("&library=onnx" if onnx_tag else ""),
            "metric": "downloads_last_30_days", "filter": "onnx" if onnx_tag else None,
            "coverage_counts": dict(Counter(row["coverage"] for row in rows)), "models": rows}


def survey_rows(path):
    try:
        data = json.loads(Path(path).read_text())
        rows = data["models"]
        if data.get("schema_version") != 1 or not isinstance(rows, list) or len(rows) > 10000:
            raise ValueError("Invalid bounded model survey")
        if not all(isinstance(row, dict) and row.get("rank") == rank and
                   {"repository", "revision", "coverage", "native_family", "graph"} <= row.keys()
                   for rank, row in enumerate(rows, 1)):
            raise ValueError("Invalid ranked model records")
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise Fault("PROTOCOL_ERROR", "Could not read the survey JSON") from error
    return rows


def surveyed_model(path, selector):
    for row in survey_rows(path):
        if selector in (row["repository"], str(row["rank"])):
            pin(row["repository"], row["revision"])
            return row
    raise Fault("NEEDS_INPUT", "Select a repository or rank present in the survey")


def assets_for(api, repository, revision, paths, max_bytes):
    paths = {path_key(path) for path in paths}
    if not 1 <= len(paths) <= 256:
        raise Fault("INPUT_LIMIT", "Build asset count exceeds the supported range")
    records = api.get_paths_info(repository, sorted(paths), revision=revision, token=False)
    selected = {}
    for record in records:
        if record.path not in paths or record.path in selected:
            raise Fault("SOURCE_CHANGED", "Unexpected entry in the pinned Hub asset inventory")
        size = getattr(record, "size", None)
        lfs = getattr(record, "lfs", None)
        digest = lfs.sha256 if lfs else getattr(record, "blob_id", "")
        expected = 64 if lfs else 40
        if type(size) is not int or not 0 <= size <= max_bytes or not re.fullmatch(r"[0-9a-f]{%s}" % expected, digest or ""):
            raise Fault("INPUT_LIMIT", "Pinned asset has missing identity or exceeds the download budget: " + record.path)
        selected[record.path] = [record.path, size, digest]
    if selected.keys() != paths:
        raise Fault("NEEDS_ASSETS", "The pinned revision lacks one or more required model files")
    if sum(entry[1] for entry in selected.values()) > max_bytes:
        raise Fault("INPUT_LIMIT", "Selected assets exceed the download budget")
    return [selected[path] for path in sorted(paths)]


def plan_model(repository, revision, *, route, graph, max_bytes):
    from huggingface_hub import HfApi

    pin(repository, revision)
    api = HfApi(endpoint="https://huggingface.co", token=False)
    info = api.model_info(repository, revision=revision, token=False,
                          expand=["sha", "gated", "siblings", "config", "safetensors", "cardData"])
    if info.sha != revision:
        raise Fault("SOURCE_CHANGED", "Hub model metadata resolved to a different revision")
    if info.gated:
        raise Fault("NEEDS_ACCESS", "The pinned build path requires a publicly accessible revision")
    paths = {s.rfilename for s in info.siblings or ()}
    architecture = model_architecture(info)
    params = info.safetensors.total if info.safetensors else None
    family = native_family(architecture, paths, params)
    method = "transformers-forward" if graph is None and route != "published" and family else "published-onnx"
    if route == "native" and method != "transformers-forward":
        raise Fault("NEEDS_ADAPTER", "No reusable native export family matches this checkpoint")
    details = {"method": method, "max_download_bytes": max_bytes}
    if method == "transformers-forward":
        selected = sorted(MODEL_ASSETS & paths)
        details.update(task=family, architecture=architecture, fp32_parameter_bytes=(params or 0) * 4)
    else:
        available = onnx_paths(paths)
        resolved = path_key(graph) if graph is not None else default_graph(api, repository, revision, paths, max_bytes)
        if not resolved or resolved not in available:
            raise Fault("NEEDS_INPUT", "Choose an existing ONNX file with --graph; this revision has no default graph")
        selected = [resolved]
        if "config.json" in paths:
            selected.append("config.json")
        details["graphs"] = [resolved]
    details["files"] = assets_for(api, repository, revision, selected, max_bytes)
    card = info.card_data
    license_id = card.get("license") if card else None
    return {"repository": repository, "revision": revision, "license": license_id if isinstance(license_id, str) else "unspecified",
            "build": details}

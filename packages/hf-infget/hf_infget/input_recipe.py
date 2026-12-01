"""Construct fixed text-input recipes from the files of qualified Hub revisions."""
import hashlib
import json
from pathlib import Path

from inference_client import Fault

from .builds import snapshot

FAMILY = "sentence-transformer.v1"
METADATA = ("modules.json", "1_Pooling/config.json", "config.json", "sentence_bert_config.json",
            "tokenizer_config.json", "tokenizer.json")
PROMPTS = {
    "plain": ("", ""),
    "bge-retrieval": ("Represent this sentence for searching relevant passages: ", ""),
    "e5-retrieval": ("query: ", "passage: "),
}


def derive_settings(metadata, review):
    modules = metadata["modules.json"]
    stages = [("", "Transformer"), ("1_Pooling", "Pooling")]
    if isinstance(modules, list) and len(modules) == 3:
        stages.append(("2_Normalize", "Normalize"))
    expected = [{"idx": index, "name": str(index), "path": path,
                 "type": "sentence_transformers.models." + name}
                for index, (path, name) in enumerate(stages)]
    if modules != expected:
        raise Fault("NEEDS_ADAPTER", "Unsupported Sentence Transformers module sequence")

    config = metadata["config.json"]
    pooling = metadata["1_Pooling/config.json"]
    sequence = metadata["sentence_bert_config.json"]
    tokenizer = metadata["tokenizer_config.json"]
    token_model = metadata["tokenizer.json"].get("model", {})
    if (config.get("model_type") not in ("bert", "mpnet", "xlm-roberta")
            or "auto_map" in config or "auto_map" in tokenizer
            or token_model.get("type") not in ("WordPiece", "Unigram") or not token_model.get("vocab")
            or not isinstance(tokenizer.get("pad_token"), str)
            or tokenizer.get("padding_side", "right") != "right"
            or tokenizer.get("truncation_side", "right") != "right"):
        raise Fault("NEEDS_ADAPTER", "Unsupported encoder or tokenizer configuration")
    modes = [key for key, enabled in pooling.items() if key.startswith("pooling_mode_") and enabled]
    supported = {"pooling_mode_cls_token": "cls", "pooling_mode_mean_tokens": "mean"}
    if (len(modes) != 1 or modes[0] not in supported or pooling[modes[0]] is not True
            or pooling.get("include_prompt", True) is not True):
        raise Fault("NEEDS_ADAPTER", "Expected one supported mean or CLS pooling mode")
    dimension = pooling.get("word_embedding_dimension")
    limit = sequence.get("max_seq_length")
    if (type(dimension) is not int or dimension <= 0 or config.get("hidden_size") != dimension
            or type(limit) is not int or not 0 < limit <= config.get("max_position_embeddings", 0)
            or limit > tokenizer.get("model_max_length", limit)):
        raise Fault("NEEDS_ADAPTER", "Embedding dimension or token limit differs across source files")
    if len(stages) == 2 and review.get("normalize_output") is not True:
        raise Fault("NEEDS_ADAPTER", "The published modules omit output normalization and need a reviewed policy")
    query, document = PROMPTS[review["prompts"]]
    prompt_config = metadata.get("config_sentence_transformers.json", {})
    saved = prompt_config.get("prompts", {})
    if (prompt_config.get("default_prompt_name") is not None
            or any(name not in ("query", "document") or val != {"query": query, "document": document}[name]
                   for name, val in saved.items())):
        raise Fault("NEEDS_ADAPTER", "Published prompts differ from the qualified retrieval policy")
    return {"dimension": dimension, "max_input_tokens": limit, "pooling": supported[modes[0]],
            "normalization": "l2", "query_prefix": query, "document_prefix": document}


def metadata_document(path, size, checksum):
    if size > 32 * 1024**2 or not path.is_file() or path.stat().st_size != size:
        raise Fault("INTEGRITY_MISMATCH", "Missing or different-sized pinned metadata: " + path.name)
    data = path.read_bytes()
    # Hub LFS uses SHA-256; ordinary files in the pinned Git tree use blob SHA-1.
    digest = (hashlib.sha256(data) if len(checksum) == 64
              else hashlib.sha1(f"blob {size}\0".encode() + data))
    if digest.hexdigest() != checksum:
        raise Fault("INTEGRITY_MISMATCH", "Pinned metadata bytes changed: " + path.name)
    return json.loads(data)


def build_input_recipe(entry, *, source_dir=None, cache_dir=None):
    review = entry.get("input_family", {}) if entry else {}
    if review.get("type") != FAMILY:
        raise Fault("NEEDS_ADAPTER", "This model has no qualified automatic text-input recipe")
    # The catalog can carry the evidence directly for models outside the ranked
    # survey. Existing ranked entries already ship it in their build inventory.
    if "qualification" in review:
        evidence = review["qualification"]
        if evidence.get("revision") != entry["revision"]:
            raise Fault("NOT_CERTIFIED", "Text-input qualification belongs to a different revision")
        files, receipts = evidence["files"], [evidence["cpu_receipt"]]
    else:
        row = next((r for r in snapshot()["models"] if (r["repository"], r["revision"]) ==
                    (entry["repository"], entry["revision"])), None)
        if not row or row.get("verification", {}).get("daemon") != "catalog":
            raise Fault("NOT_CERTIFIED", "The release lacks a qualified receipt for this checkpoint")
        files, receipts = row["build"]["files"], row["verification"].get("cpu_receipts", [])
    inventory = {name: (size, checksum) for name, size, checksum in files}
    if not set(METADATA).issubset(inventory):
        raise Fault("NEEDS_ADAPTER", "The pinned inventory lacks the embedding layout or tokenizer")
    names = list(METADATA)
    if "config_sentence_transformers.json" in inventory:
        names.append("config_sentence_transformers.json")
    metadata = {}
    for name in names:
        if source_dir is None:
            from huggingface_hub import hf_hub_download
            from huggingface_hub.errors import LocalEntryNotFoundError

            args = {"revision": entry["revision"], "cache_dir": cache_dir}
            try:
                path = hf_hub_download(entry["repository"], name, local_files_only=True, **args)
            except LocalEntryNotFoundError:
                path = hf_hub_download(entry["repository"], name, **args)
        else:
            path = Path(source_dir) / name
        metadata[name] = metadata_document(Path(path), *inventory[name])
    settings = derive_settings(metadata, review)
    if not any(r.get("recipe", entry["recipe_id"]) == entry["recipe_id"]
               and r.get("dimension", r.get("dimensions")) == settings["dimension"] for r in receipts):
        raise Fault("NOT_CERTIFIED", "No qualified CPU embedding receipt matches the derived dimension")
    return {"schema_version": 1, "family": FAMILY, "repository": entry["repository"], "revision": entry["revision"],
            "recipe_id": entry["recipe_id"], "task": "embedding", "input_type": "text", "target": "cpu",
            "tokenizer": "tokenizer.json", "network": "model", "output_tensor": "last_hidden_state",
            "settings": settings,
            "source_digests": {name: inventory[name][1] for name in names}}


def check_install_plan(entry, plan, cache_dir):
    contract = build_input_recipe(entry, cache_dir=cache_dir)
    # The first two recipe IDs predate an explicit empty document prefix.
    settings = plan.get("settings", {})
    if {"document_prefix": "", **settings} != contract["settings"]:
        raise Fault("PLAN_CHANGED", "Derived text-input settings differ from the daemon's reviewed plan")

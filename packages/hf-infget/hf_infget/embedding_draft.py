"""Generate pinned profile drafts for the existing managed embedding worker."""
import hashlib
from pathlib import Path
import re
import tempfile

from inference_client import Fault
from inference_client.codec import canonical
from .builds import fetch_assets
from .coverage import assets_for, pin
from .input_recipe import FAMILY, METADATA, derive_settings, metadata_document

LAYOUT = ("modules.json", "1_Pooling/config.json", "sentence_bert_config.json")
OPTIONAL = ("config_sentence_transformers.json", "special_tokens_map.json", "vocab.txt",
            "sentencepiece.bpe.model", "tokenizer.model")
GRAPH = "onnx/model.onnx"
WEIGHTS = "model.safetensors"


def draft(repository, revision, name, *, prompts, normalize, cache_dir):
    from huggingface_hub import HfApi

    pin(repository, revision)
    if not re.fullmatch(r"[a-z][a-z0-9-]{1,59}", name):
        raise Fault("PROTOCOL_ERROR", "Use a lowercase catalog name with letters, digits and hyphens")
    api = HfApi(endpoint="https://huggingface.co", token=False)
    model = api.model_info(repository, revision=revision, token=False, expand=["gated", "sha", "siblings"])
    if model.sha != revision or model.gated:
        raise Fault("SOURCE_CHANGED", "Embedding draft needs a public immutable revision")
    paths = {file.rfilename for file in model.siblings or ()}
    if not set((*METADATA, GRAPH, WEIGHTS)) <= paths:
        raise Fault("NEEDS_ADAPTER", "Draft requires a standard Sentence Transformers layout and canonical ONNX graph")
    files = assets_for(api, repository, revision, set(METADATA) | (set(OPTIONAL) & paths), 32 * 1024**2)
    weights, graph = assets_for(api, repository, revision, [WEIGHTS, GRAPH], 2 * 1024**3)
    if any(len(record[2]) != 64 for record in (graph, weights)):
        raise Fault("NEEDS_ADAPTER", "Draft requires Hub SHA-256 identities for graph and native weights")
    review = {"type": FAMILY, "prompts": prompts}
    if normalize:
        review["normalize_output"] = True
    with tempfile.TemporaryDirectory(prefix="hf-input-recipe-") as path:
        folder = Path(path)
        fetch_assets({"repository": repository, "revision": revision, "build": {"files": files}},
                     folder, cache_dir, token=False)
        docs = {file: metadata_document(folder / file, size, digest) for file, size, digest in files
                if file in METADATA or file == "config_sentence_transformers.json"}
        settings = derive_settings(docs, review)
        digests = {file: hashlib.sha256((folder / file).read_bytes()).hexdigest() for file, _, _ in files}
    profile = {"source": repository, "config_digest": hashlib.sha256(canonical(docs["config.json"])).hexdigest(),
               "layout_digest": hashlib.sha256(canonical([docs[file] for file in LAYOUT])).hexdigest(),
               "weights_sha256": weights[2], "graphs": {GRAPH: graph[2]}, "processor_sha256": digests,
               "settings": settings, "reference_prompt_policy": prompts}
    catalog = {"repository": repository, "revision": revision, "model_class": "text embedding",
               "recipe_id": name + ".v1", "task": "embedding", "target": "cpu", "name": name,
               "preparation": "upstream-onnx", "pack": "text_embedding", "aliases": []}
    return {"schema_version": 1, "status": "requires_local_qualification", "profile_key": name,
            "profile": profile, "catalog_entry": catalog, "input_family": review, "metadata_inventory": files}

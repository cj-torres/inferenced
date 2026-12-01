import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

coverage = pytest.importorskip("hf_infget.coverage")


def model(repo, *, graph=(), architecture=None, assets=(), gated=False):
    return SimpleNamespace(id=repo, sha="a" * 40, downloads=42, pipeline_tag="text-classification",
                           config={"architectures": [architecture]} if architecture else {},
                           siblings=[SimpleNamespace(rfilename=name) for name in [*graph, *assets]],
                           safetensors=SimpleNamespace(total=10), gated=gated)


def test_survey_distinguishes_reusable_candidates_and_exact_pin_evidence():
    m = model("me/classifier", graph=["onnx/model.onnx"], architecture="BertForSequenceClassification",
              assets=["model.safetensors", "tokenizer.json", "config.json"])
    answer = coverage.to_row(m, 145, {})
    assert answer["coverage"] == "native_candidate" and answer["native_family"] == "sequence-classification"
    assert answer["graph"] == "onnx/model.onnx"
    assert coverage.to_row(m, 145, {(m.id, "b" * 40): "daemon_shortcut"}) == answer
    assert coverage.to_row(m, 145, {(m.id, m.sha): "daemon_shortcut"})["coverage"] == "daemon_shortcut"
    m.gated = "manual"
    unavailable = coverage.to_row(m, 145, {})
    assert not unavailable["native_family"] and unavailable["graph"] is None and unavailable["coverage"] == "gated"


def test_common_onnx_component_is_reported_as_a_component():
    m = model("me/speech", graph=["onnx/encoder_model.onnx", "onnx/decoder_model.onnx"])
    answer = coverage.to_row(m, 4, {})
    assert answer["coverage"] == "published_candidate"
    assert answer["graph_component_only"] is True and answer["onnx_files"] == 2
    m = model("me/speech", graph=["first.onnx", "second.onnx"])
    assert coverage.to_row(m, 4, {})["coverage"] == "select_graph"


def test_inventory_hash_and_download_budget_are_required():
    api = SimpleNamespace(get_paths_info=lambda *a, **k: [
        SimpleNamespace(path="config.json", size=12, blob_id="d"*40, lfs=None),
        SimpleNamespace(path="onnx/model.onnx", size=80, blob_id="b"*40, lfs=SimpleNamespace(sha256="c"*64)),
    ])
    paths = ["onnx/model.onnx", "config.json"]
    assert coverage.assets_for(api, "me/model", "a"*40, paths, 100)[1] == [paths[0], 80, "c"*64]
    with pytest.raises(coverage.Fault, match="download budget"):
        coverage.assets_for(api, "me/model", "a"*40, paths, 91)
    with pytest.raises(coverage.Fault, match="relative"):
        coverage.assets_for(api, "me/model", "a"*40, ["onnx/../model.onnx"], 100)


def test_broker_bundle_uses_independent_results_and_keeps_dynamic_token_bounds(tmp_path):
    from hf_infget.tensor_profile import make_forward_profile

    graph = b"fixture onnx bytes"
    digest = hashlib.sha256(graph).hexdigest()
    (tmp_path / "model.onnx").write_bytes(graph)
    (tmp_path / "input-recipe.json").write_text('{"max_tokens":32}')
    (tmp_path / "forward-fixtures.json").write_text(json.dumps([{"inputs": {}, "outputs": {}}] * 8))
    report = {"reference": {"tolerance": .001, "engine": "transformers_native_forward"}, "graphs": {
        "model.onnx": {"sha256": digest, "external_data": {},
                       "inputs": [{"name": "input_ids", "type": "tensor(int64)", "shape": [1, "tokens"]}],
                       "outputs": [{"name": "logits", "type": "tensor(float)", "shape": [1, "tokens", 5]}]}}}
    make_forward_profile(tmp_path, {"repository": "org/model", "revision": "e" * 40, "license": "mit"}, report)
    assert report["broker_bundle"] and "bundle/model.onnx" in report["graphs"]
    assert (tmp_path / "bundle/model.onnx").read_bytes() == graph
    contract = json.loads((tmp_path / "contract.json").read_text())
    assert contract["outputs"]["logits"]["shape"] == [1, [1, 32], 5]
    fixture = json.loads((tmp_path / "bundle/reference.json").read_text())
    assert fixture["baseline"]["engine"] == "transformers_native_forward" and len(fixture["cases"]) == 8


def test_batch_reuses_retained_receipt_and_counts_native_separately(tmp_path, monkeypatch):
    import hf_infget.coverage_batch as batch

    survey_file = tmp_path / "survey.json"
    candidate = coverage.to_row(model("me/model", graph=["model.onnx"]), 1, {})
    survey_file.write_text(json.dumps({"schema_version": 1, "models": [candidate]}))
    monkeypatch.setattr(batch, "plan_model", lambda *args, **kwargs: {"plan": "fixture"})
    calls = []

    def build(plan, output, python, cache):
        calls.append(output)
        output.mkdir()
        (output / "model.onnx").touch()
        receipt = dict(repository=candidate["repository"], revision=candidate["revision"], method="published-onnx",
                       graphs={"model.onnx": {"synthetic_run": {"status": "passed"}}})
        (output / "build-receipt.json").write_text(json.dumps(receipt))

    monkeypatch.setattr(batch, "build", build)
    options = dict(route="published", after=0, count=1, workers=1, max_bytes=1024, cache_dir=None)
    for _ in range(2):
        result = batch.build_batch(survey_file, tmp_path / "outputs", Path("/python"), **options)
        assert result["counts"] == {"synthetic_run": 1}
    assert len(calls) == 1


def test_portable_text_request_uses_pinned_tokenizer_and_pair(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    from hf_infget.forward_input import text_request

    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel({"<unk>":0, "bird":1, "flies":2}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    file = tmp_path / "tokenizer.json"
    tokenizer.save(str(file))
    sha = hashlib.sha256(file.read_bytes()).hexdigest()
    (tmp_path / "contract.json").write_text('{"inputs": {"input_ids": {}, "attention_mask": {}}}')
    (tmp_path / "input-recipe.json").write_text(json.dumps({"type": "fast-tokenizer", "tokenizer": "tokenizer.json",
                                                        "tokenizer_sha256": sha, "max_tokens": 16, "truncation_side": "right"}))
    request = text_request(tmp_path, "local", "bird", "flies")
    assert request["input"]["input_ids"] == {"dtype": "int64", "shape": [1, 2], "values": [1, 2]}
    file.write_text("{}")
    with pytest.raises(coverage.Fault, match="Tokenizer bytes differ"):
        text_request(tmp_path, "local", "bird")


def test_published_prefers_a_conventional_small_variant_within_budget():
    sizes = {"onnx/model.onnx": 15, "onnx/model.onnx_data": 190, "config.json": 4,
             "onnx/model_quantized.onnx": 61}
    api = SimpleNamespace(get_paths_info=lambda *args, **kwargs: [
        SimpleNamespace(path=name, size=sizes[name]) for name in args[1]])
    assert coverage.default_graph(api, "me/model", "a"*40, set(sizes), 300) == "onnx/model.onnx"
    assert coverage.default_graph(api, "me/model", "a"*40, set(sizes), 80) == "onnx/model_quantized.onnx"
    with pytest.raises(coverage.Fault, match="download budget"):
        coverage.default_graph(api, "me/model", "a"*40, set(sizes), 60)

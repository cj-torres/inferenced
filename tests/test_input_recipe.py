import hashlib
import json

import pytest

cli = pytest.importorskip("hf_infget.cli")
from hf_infget import input_recipe

ENTRY = {"name": "example", "aliases": [], "repository": "example/encoder", "revision": "1" * 40,
         "recipe_id": "example.v1", "task": "embedding", "pack": "text_embedding",
         "input_family": {"type": input_recipe.FAMILY, "prompts": "e5-retrieval"}}


def documents():
    return {
        "modules.json": [
            {"idx": i, "name": str(i), "type": "sentence_transformers.models." + name, "path": path}
            for i, (name, path) in enumerate([("Transformer", ""), ("Pooling", "1_Pooling"),
                                               ("Normalize", "2_Normalize")])],
        "config.json": {"model_type": "bert", "hidden_size": 384, "max_position_embeddings": 512},
        "1_Pooling/config.json": {"word_embedding_dimension": 384, "pooling_mode_mean_tokens": True},
        "sentence_bert_config.json": {"max_seq_length": 128},
        "tokenizer_config.json": {"pad_token": "[PAD]"},
        "tokenizer.json": {"model": {"type": "WordPiece", "vocab": {"[PAD]": 0}}},
    }


def test_recipe_uses_pinned_metadata_and_qualified_dimension(tmp_path, monkeypatch, capsys):
    assets = []
    for name, doc in documents().items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        data = json.dumps(doc).encode()
        path.write_bytes(data)
        assets.append([name, len(data), hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()])
    row = {**ENTRY, "build": {"files": assets}, "verification": {"daemon": "catalog",
           "cpu_receipts": [{"recipe": ENTRY["recipe_id"], "dimension": 384}]}}
    monkeypatch.setattr(cli, "catalog", lambda: [ENTRY])
    monkeypatch.setattr(input_recipe, "snapshot", lambda: {"models": [row]})
    monkeypatch.setattr(cli, "API", lambda *a, **k: pytest.fail("opened a daemon connection"))
    cmd = ["build-recipe", "example", "--source-dir", str(tmp_path)]
    assert cli.main(cmd) == 0
    recipe = json.loads(capsys.readouterr().out)
    assert recipe["settings"] == {"dimension": 384, "pooling": "mean", "normalization": "l2",
                                   "max_input_tokens": 128, "query_prefix": "query: ", "document_prefix": "passage: "}
    assert set(recipe["source_digests"]) == set(documents())
    inline = {**ENTRY, "input_family": {**ENTRY["input_family"], "qualification": {
        "revision": ENTRY["revision"], "files": assets, "cpu_receipt": row["verification"]["cpu_receipts"][0]}}}
    monkeypatch.setattr(input_recipe, "snapshot", lambda: pytest.fail("used ranked inventory for a separate pin"))
    assert input_recipe.build_input_recipe(inline, source_dir=tmp_path) == recipe
    monkeypatch.setattr(input_recipe, "snapshot", lambda: {"models": [row]})
    original = input_recipe.build_input_recipe
    monkeypatch.setattr(input_recipe, "build_input_recipe", lambda entry, cache_dir: original(entry, source_dir=tmp_path))
    input_recipe.check_install_plan(ENTRY, {"settings": recipe["settings"]}, None)
    with pytest.raises(cli.Fault, match="differ from the daemon"):
        input_recipe.check_install_plan(ENTRY, {"settings": {**recipe["settings"], "pooling": "cls"}}, None)
    with pytest.raises(cli.Fault, match="qualified receipt"):
        original({**ENTRY, "revision": "2" * 40}, source_dir=tmp_path)
    row["verification"]["cpu_receipts"][0]["dimension"] = 1024
    with pytest.raises(cli.Fault, match="dimension"):
        original(ENTRY, source_dir=tmp_path)
    token_file = tmp_path / "tokenizer.json"
    token_file.write_bytes(token_file.read_bytes().replace(b"WordPiece", b"Arbitrary"))
    with pytest.raises(cli.Fault, match="bytes changed"):
        original(ENTRY, source_dir=tmp_path)


def test_pooling_prefixes_and_explicit_normalization():
    docs = documents()
    docs["1_Pooling/config.json"] = {"word_embedding_dimension": 384, "pooling_mode_cls_token": True}
    docs["modules.json"].pop()
    policy = {"prompts": "bge-retrieval", "normalize_output": True}
    settings = input_recipe.derive_settings(docs, policy)
    assert settings["pooling"] == "cls"
    assert settings["query_prefix"].startswith("Represent this sentence")
    assert settings["document_prefix"] == ""
    with pytest.raises(cli.Fault, match="normalization"):
        input_recipe.derive_settings(docs, {"prompts": "plain"})
    docs["1_Pooling/config.json"]["pooling_mode_mean_tokens"] = True
    with pytest.raises(cli.Fault, match="one supported"):
        input_recipe.derive_settings(docs, policy)


@pytest.mark.parametrize(("name", "changes"), [
    ("config.json", {"auto_map": {"AutoModel": "custom.Class"}}),
    ("tokenizer_config.json", {"padding_side": "left"}),
    ("sentence_bert_config.json", {"max_seq_length": 513}),
    ("1_Pooling/config.json", {"word_embedding_dimension": 128}),
    ("config_sentence_transformers.json", {"prompts": {"query": "unreviewed"}}),
])
def test_unsupported_layout_is_declined(name, changes):
    docs = documents()
    docs.setdefault(name, {}).update(changes)
    with pytest.raises(cli.Fault) as error:
        input_recipe.derive_settings(docs, ENTRY["input_family"])
    assert error.value.code == "NEEDS_ADAPTER"


def test_custom_module_and_unqualified_model_are_declined():
    docs = documents()
    docs["modules.json"][0]["type"] = "publisher.custom.Transformer"
    with pytest.raises(cli.Fault, match="module sequence"):
        input_recipe.derive_settings(docs, ENTRY["input_family"])
    with pytest.raises(cli.Fault, match="no qualified"):
        input_recipe.build_input_recipe(None)


def test_all_automatic_catalog_entries_have_pinned_tokenizer_and_receipt():
    rows = {(row["repository"], row["revision"]): row for row in input_recipe.snapshot()["models"]}
    for entry in cli.catalog():
        if "input_family" not in entry:
            continue
        family = entry["input_family"]
        assert family["prompts"] in input_recipe.PROMPTS
        if "qualification" in family:
            record = family["qualification"]
            assert record["revision"] == entry["revision"]
            assert record["cpu_receipt"]["recipe"] == entry["recipe_id"]
            assert record["cpu_receipt"]["dimension"] > 0
            files = record["files"]
        else:
            row = rows[entry["repository"], entry["revision"]]
            assert row["verification"]["daemon"] == "catalog"
            files = row["build"]["files"]
        assert set(input_recipe.METADATA) <= {name for name, _, _ in files}


def test_previous_install_journal_checks_recipe_before_qualifying(tmp_path, monkeypatch):
    from types import SimpleNamespace

    journal = {**{k: ENTRY[k] for k in ("repository", "revision", "recipe_id", "task", "pack", "name")},
               "import_id": "old-import", "key": "key", "targets": ["cpu"], "source_set_id": "src",
               "inventory": {"sources": [{"origin": {"reference": ENTRY["repository"], "revision": ENTRY["revision"]}}]}}
    methods = []

    class Service:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def call(self, method, *args, **kwargs):
            methods.append(method)
            assert method == "packages.plan"
            return {"job_id": "j"}

    class Packages:
        def __init__(self, api):
            pass

        def wait(self, job, **kwargs):
            return {"status": "READY", "plan_id": "p", "task": ENTRY["task"],
                    "recipe": ENTRY["recipe_id"], "settings": {"pooling": "wrong"}}

    monkeypatch.setattr(cli, "API", lambda *args, **kwargs: Service())
    monkeypatch.setattr(cli, "Packages", Packages)
    monkeypatch.setattr(cli, "catalog", lambda: [ENTRY])
    monkeypatch.setattr(cli, "provision_catalog_recipe", lambda *args: None)
    monkeypatch.setattr(input_recipe, "build_input_recipe", lambda entry, cache_dir: {
        "settings": input_recipe.derive_settings(documents(), entry["input_family"])})
    args = SimpleNamespace(command="resume", timeout=5, socket=None, cache_dir=None)
    with pytest.raises(cli.Fault, match="differ from the daemon"):
        cli.run(args, journal, tmp_path / "import.json")
    assert methods == ["packages.plan"]

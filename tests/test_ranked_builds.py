import hashlib
import json
import re
from pathlib import Path

import pytest

builds = pytest.importorskip("hf_infget.builds")
cli = pytest.importorskip("hf_infget.cli")


def test_complete_ranked_snapshot_uses_immutable_nonoverlapping_entries():
    models = builds.snapshot()["models"]
    assert [r["rank"] for r in models] == list(range(1, 101))
    assert len({r["repository"] for r in models}) == 100
    assert [r["downloads"] for r in models] == sorted((r["downloads"] for r in models), reverse=True)
    for r in models:
        assert re.fullmatch("[0-9a-f]{40}", r["revision"])
        assert ("build" in r) != ("blocked_reason" in r)
        if "build" not in r:
            assert r["blocked_reason"]
            continue
        files = r["build"]["files"]
        paths = {name for name, _, _ in files}
        assert files and len(files) == len(paths)
        for name, size, checksum in files:
            assert name == str(Path(name)) and not Path(name).is_absolute() and ".." not in Path(name).parts
            assert type(size) is int and size >= 0 and re.fullmatch(r"(?:[a-f0-9]{40}|[a-f0-9]{64})", checksum)
        assert set(r["build"].get("graphs", [])).issubset(paths)


def test_offline_query_and_blocked_build_make_no_requests(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(builds, "fetch_assets", lambda *args: pytest.fail("unexpected download"))
    assert cli.main(["builds", "2"]) == 0
    row, = json.loads(capsys.readouterr().out)["models"]
    assert row["repository"] == "argmaxinc/whisperkit-coreml" and row["blocked_reason"]
    assert cli.main(["build-onnx", row["repository"], "--output", str(tmp_path/"out"), "--python", "/missing"]) == 4
    assert not list(tmp_path.iterdir())


def test_atomic_build_verifies_git_and_lfs_and_protects_existing_output(tmp_path, monkeypatch):
    import huggingface_hub
    payload = tmp_path/"payload"
    payload.write_bytes(b"abc")
    digest = hashlib.sha256(b"abc").hexdigest()
    git_sha = hashlib.sha1(b"blob 3\0abc").hexdigest()
    row = {"repository": "a/b", "revision": "f"*40, "build": {"method": "upstream-onnx",
           "graphs": ["onnx/model.onnx"], "files": [["onnx/model.onnx", 3, digest], ["config.json", 3, git_sha]]}}
    def download(repo, name, revision, cache_dir):
        assert repo == row["repository"] and revision == row["revision"]
        return payload
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(builds, "worker_prefix", lambda p: tmp_path)
    def check(prefix, source, output, plan):
        assert (output/"onnx/model.onnx").read_bytes() == b"abc"
        (output/"graph-check.json").write_text(json.dumps({"graphs": {"onnx/model.onnx": {"sha256": digest}}}))
    monkeypatch.setattr(builds, "run_worker", check)
    dest = tmp_path/"artifact"
    assert builds.build(row, dest, "python")["revision"] == row["revision"]
    assert (dest/"build-receipt.json").is_file() and (dest/"config.json").is_file()
    with pytest.raises(builds.Fault, match="new output"):
        builds.build(row, dest, "python")
    payload.write_bytes(b"bad")
    with pytest.raises(builds.Fault, match="verification"):
        builds.build(row, tmp_path/"failed", "python")
    assert not (tmp_path/"failed").exists() and not list(tmp_path.glob(".inferenced-build-*"))


def test_fp32_parameter_floor_checked_before_download(tmp_path, monkeypatch):
    row = {"build": {"method": "optimum-onnx", "fp32_parameter_bytes": 20}}
    monkeypatch.setattr(builds, "memory_ceiling", lambda: 19)
    monkeypatch.setattr(builds, "fetch_assets", lambda *args: pytest.fail("started download"))
    with pytest.raises(builds.Fault, match="parameters alone"):
        builds.build(row, tmp_path / "result", "python")


def test_reference_cache_rechecks_bytes_and_supports_offline_build(tmp_path, monkeypatch):
    from io import BytesIO
    from huggingface_hub import constants
    from urllib import request

    data = b"fixture source bytes"
    checksum = hashlib.sha256(data).hexdigest()
    spec = {"repository": "hexgrad/kokoro", "revision": "dfb907a02bba8152ca444717ca5d78747ccb4bec",
            "files": [["kokoro/model.py", len(data), checksum]]}
    calls = []
    def get(url, timeout):
        calls.append(url)
        return BytesIO(data)
    monkeypatch.setattr(request, "urlopen", get)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    cache = tmp_path / "cache"
    builds.fetch_reference_code(spec, tmp_path / "first", cache)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    builds.fetch_reference_code(spec, tmp_path / "second", cache)
    assert len(calls) == 1
    assert (tmp_path / "second/reference-code/kokoro/model.py").read_bytes() == data
    (cache / "inferenced-reference-code" / checksum).write_bytes(b"X" * len(data))
    with pytest.raises(builds.Fault, match="offline cache"):
        builds.fetch_reference_code(spec, tmp_path / "third", cache)
    assert len(calls) == 1


def test_every_catalog_pin_in_dated_report_has_an_actual_cpu_receipt():
    entries = cli.catalog()
    for row in builds.snapshot()["models"]:
        claimed = builds.describe(row, entries)["daemon_shortcuts"]
        proof = row["verification"]
        assert bool(claimed) == (proof.get("daemon") == "catalog")
        if claimed or proof.get("daemon") == "tensor":
            assert proof["cpu_receipts"] and all(proof["cpu_receipts"])
        if "standalone_graphs" in proof:
            assert "build" in row
            assert all(re.fullmatch("[0-9a-f]{64}", digest) for digest in proof["standalone_graphs"].values())


def test_companion_inventory_is_pinned_and_accounted_for():
    row = builds.select_model(builds.snapshot()["models"], "90")
    plan = row["build"]
    companion, = plan["companion_sources"]
    assert companion["repository"] == "onnx-community/Qwen3-TTS-12Hz-1.7B-Base"
    assert re.fullmatch("[0-9a-f]{40}", companion["revision"])
    assert companion["prefix"] == "converted"
    objects = plan["files"] + companion["files"]
    assert builds.describe(row, [])["download_bytes"] == sum(size for _, size, _ in objects)
    assert all(re.fullmatch(r"(?:[a-f0-9]{40}|[a-f0-9]{64})", checksum) for _,_,checksum in objects)

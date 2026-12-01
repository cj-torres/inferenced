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
        for companion in r["build"].get("companion_sources", []):
            assert re.fullmatch(r"[a-f0-9]{40}", companion["revision"])
            prefix = companion["prefix"]
            assert prefix not in {"", ".", ".."} and Path(prefix).name == prefix
            paths.update(f"{prefix}/{name}" for name, _, _ in companion["files"])
        assert set(r["build"].get("graphs", [])).issubset(paths)


def test_offline_query_and_blocked_build_make_no_requests(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(builds, "fetch_assets", lambda *args: pytest.fail("unexpected download"))
    assert cli.main(["builds", "42"]) == 0
    row, = json.loads(capsys.readouterr().out)["models"]
    assert row["repository"] == "ai-coustics/quail-voice-focus" and row["blocked_reason"]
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
    def linked_output(prefix, source, output, plan):
        check(prefix, source, output, plan)
        (output / "model-alias").symlink_to("onnx/model.onnx")

    with monkeypatch.context() as patch:
        patch.setattr(builds, "run_worker", linked_output)
        with pytest.raises(builds.Fault, match="nonportable"):
            builds.build(row, tmp_path / "linked", "python")
        assert not (tmp_path / "linked").exists()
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


def test_offline_coverage_counts_partition_the_selected_rows(capsys):
    from collections import Counter

    assert cli.main(["builds"]) == 0
    summary = json.loads(capsys.readouterr().out)
    counts = Counter(row["coverage"] for row in summary["models"])
    assert summary["coverage_counts"] == counts and sum(counts.values()) == 100
    assert all(counts[key] > 0 for key in ("daemon_shortcut", "daemon_tensor", "standalone_onnx", "needs_adapter_or_access"))


def test_download_estimate_counts_pinned_reference_sources():
    row = builds.select_model(builds.snapshot()["models"], "28")
    plan = row["build"]
    objects = plan["files"] + plan["reference_code"]["files"]
    assert builds.describe(row, [])["download_bytes"] == sum(size for _, size, _ in objects)


def test_installed_downloader_contains_every_selected_worker_and_resource():
    from importlib.resources import files

    package = files("hf_infget")
    methods = {r["build"]["method"] for r in builds.snapshot()["models"] if r.get("build")}
    for method in methods - {"upstream-onnx", "optimum-onnx"}:
        assert package.joinpath(builds.CUSTOM_WORKERS[method]).is_file()
    for method, (name, mount) in builds.WORKER_RESOURCES.items():
        assert method in methods and package.joinpath(name).is_file()
        assert Path(mount).parent == Path("/")

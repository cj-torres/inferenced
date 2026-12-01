import json
from types import SimpleNamespace

import pytest

cli = pytest.importorskip("hf_infget.cli")
top = pytest.importorskip("hf_infget.top")


def model(name, downloads, tag="text-generation"):
    return SimpleNamespace(id=name, sha="a" * 40, downloads=downloads, pipeline_tag=tag)


def catalog_entry(name, sha):
    return {"repository": name, "revision": sha, "task": "generation", "target": "cpu",
            "recipe_id": "test.v1", "name": "example"}


@pytest.mark.parametrize("tie_order", [("z", "a", "b"), ("a", "b", "z")])
def test_cutoff_ties_use_repository_id_and_exact_revision(tie_order, monkeypatch):
    def ranked():
        yield model("org/leader", 50)
        for item in tie_order:
            yield model("org/" + item, 20, None)
        yield model("org/tail", 19)
        pytest.fail("consumed models below the cutoff")

    monkeypatch.setattr(top, "ranked_hub_models", ranked)
    catalog = [catalog_entry("org/leader", "a" * 40), catalog_entry("org/b", "b" * 40)]
    result = top.top_models(3, catalog)
    rows = result["models"]
    assert result["metric"] == "downloads_last_30_days"
    assert [r["repository"] for r in rows] == ["org/leader", "org/a", "org/b"]
    assert [r["rank"] for r in rows] == [1, 2, 3]
    assert [r["downloads"] for r in rows] == [50, 20, 20]
    assert [r["coverage"] for r in rows] == ["exact_catalog_match", "unqualified", "different_catalog_revision"]
    assert rows[0]["catalog"][0]["name"] == "example"
    assert rows[1]["pipeline_tag"] is None and not rows[1]["catalog"]
    assert rows[2]["revision"] == "a" * 40 and rows[2]["catalog"][0]["revision"] == "b" * 40


def test_top_cli_only_lists_public_metadata(tmp_path, monkeypatch, capsys):
    hub = pytest.importorskip("huggingface_hub")
    asked = []

    class Hub:
        def __init__(self, *, endpoint, token):
            assert (endpoint, token) == ("https://huggingface.co", False)

        def list_models(self, **options):
            asked.append(options)
            return [model("org/first", 9), model("org/second", 4)]

    def forbidden(*args, **kwargs):
        pytest.fail("discovery invoked acquisition, installation or the daemon")

    monkeypatch.setattr(hub, "HfApi", Hub)
    monkeypatch.setattr(hub, "hf_hub_download", forbidden)
    for name in ("API", "ensure_recipe", "resolve", "save"):
        monkeypatch.setattr(cli, name, forbidden)
    assert cli.main(["--state-dir", str(tmp_path), "top", "--limit", "1"]) == 0
    assert [r["repository"] for r in json.loads(capsys.readouterr().out)["models"]] == ["org/first"]
    assert asked == [{"sort": "downloads", "expand": ["downloads", "sha", "pipeline_tag"]}]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("limit", [0, -1])
def test_invalid_limit_makes_no_network_request(limit, monkeypatch):
    monkeypatch.setattr(top, "ranked_hub_models", lambda: pytest.fail("contacted the Hub"))
    with pytest.raises(top.Fault, match="positive integer"):
        top.top_models(limit, [])


def test_hub_connection_failure_is_retryable(monkeypatch):
    from httpx import ConnectError
    from huggingface_hub import HfApi

    def unavailable(self, **options):
        raise ConnectError("connection refused")

    monkeypatch.setattr(HfApi, "list_models", unavailable)
    with pytest.raises(top.Fault) as caught:
        top.top_models(1, [])
    assert caught.value.code == "HUB_UNAVAILABLE" and caught.value.retryable

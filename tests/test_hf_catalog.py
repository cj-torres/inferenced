import json
import re
from types import SimpleNamespace

import pytest

cli = pytest.importorskip("hf_infget.cli")


def test_catalog_is_offline_and_uses_immutable_pins(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "API", lambda *args, **kwargs: pytest.fail("opened the daemon"))
    opts = ["--state-dir", str(tmp_path)]
    assert cli.main([*opts, "catalog"]) == 0
    models = json.loads(capsys.readouterr().out)["models"]
    assert len({row["repository"] for row in models}) == len(models)
    assert all(re.fullmatch("[0-9a-f]{40}", row["revision"]) for row in models)
    assert cli.main([*opts, "install", "unlisted/model"]) == 4
    assert list(tmp_path.iterdir()) == []


def test_hub_must_return_the_requested_commit(monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    monkeypatch.setattr(hub.HfApi, "model_info", lambda *args, **kw: SimpleNamespace(sha="b" * 40))
    with pytest.raises(cli.Fault, match="different commit"):
        cli.resolve("test/fixture", "a" * 40)


def test_catalog_install_resumes_without_replanning_or_rebinding(tmp_path, monkeypatch, capsys):
    row = cli.catalog()[0]
    calls = []
    returned_registration = {"registered": True, "name": row["name"]}

    class Service:
        capabilities = {"package_preparation_v1"}
        configured = False
        lost_reply = True
        failed = True

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def call(self, method, params=None, **kwargs):
            calls.append((method, params))
            if method == "status":
                return {"preparation": {"reference_worker_configured": self.configured, "default_targets": ["cpu"]}}
            if method == "recipes.list":
                return {"recipes": [{"recipe": row["recipe_id"], "tasks": [row["task"]]}]}
            if method == "sources.create":
                return {"source_set_id": "source"}
            if method == "sources.get":
                return {"state": "SEALED"}
            if method == "sources.release":
                return {"released": True}
            if method == "packages.plan":
                return {"job_id": "plan-job"}
            if method == "packages.prepare":
                return {"job_id": "build-job"}
            if method == "preparation.wait":
                return {"revision": 1, "state": "SUCCEEDED"}
            if method == "preparation.get":
                return {"state": "FAILED", "attempt": 0}
            if method == "preparation.resume":
                assert params["job_id"] == "build-job"
                self.failed = False
                return {"state": "QUEUED"}
            if method == "preparation.result":
                if params["job_id"] == "plan-job":
                    return {"status": "READY", "recipe": row["recipe_id"], "task": row["task"], "plan_id": "plan"}
                if self.failed:
                    raise cli.Fault("PREPARATION_FAILED", "Reference stage failed")
                return {"prepared_id": "checked"}
            if method == "registration.commit":
                if self.lost_reply:
                    self.lost_reply = False
                    raise ConnectionError("reply lost")
                return returned_registration
            pytest.fail(method)

    service = Service()
    monkeypatch.setattr(cli, "API", lambda *a, **k: service)

    def resolve(repository, revision):
        assert (repository, revision) == (row["repository"], row["revision"])
        return {"sources": [], "files": []}

    monkeypatch.setattr(cli, "resolve", resolve)
    opts = ["--state-dir", str(tmp_path)]
    assert cli.main([*opts, "install", row["repository"]]) == 4
    err = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert err["error"]["code"] == "NEEDS_EXPORT"
    assert [method for method, _ in calls] == ["status"]

    resume = [*opts, "resume", err["import_id"]]
    service.configured = True
    assert cli.main(resume) == 7
    assert "PREPARATION_FAILED" in capsys.readouterr().err
    assert all(method != "registration.commit" for method, _ in calls)
    assert cli.main(resume) == 7
    capsys.readouterr()
    assert cli.main(resume) == 0
    assert json.loads(capsys.readouterr().out)["registered"] is True
    assert [method for method, _ in calls].count("packages.prepare") == 1
    request, = [p["request"] for method, p in calls if method == "packages.plan"]
    assert (request["recipe_id"], request["task"]) == (row["recipe_id"], row["task"])
    assert request["targets"] == ["cpu"] and request["require_all_targets"]
    commits = [p for method, p in calls if method == "registration.commit"]
    assert len(commits) == 2 and commits[0] == commits[1]
    assert commits[0]["prepared_id"] == "checked" and commits[0]["expected_name_binding"] is None
    assert calls[-1][0] == "sources.release"

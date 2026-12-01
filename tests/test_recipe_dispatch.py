"""Isolation of optional first-party model-class code from the daemon."""

import pytest

from system_inference.appliance import recipe_modules
from system_inference.protocol import Fault


def test_known_class_loads_only_its_requested_stage(monkeypatch):
    modules = []
    monkeypatch.setattr(recipe_modules, "import_module", modules.append)
    recipe_modules.stage("siglip2-pillow.v1", "pipeline")
    assert modules == ["inferenced_recipe_siglip2.pipeline"]

    with pytest.raises(Fault) as problem:
        recipe_modules.stage("unknown.python.module", "pipeline")
    assert problem.value.code == "NEEDS_ADAPTER"
    assert len(modules) == 1


@pytest.mark.parametrize("missing", ["inferenced_recipe_whisper", "soundfile"])
def test_missing_recipe_is_distinguished_from_a_broken_worker(monkeypatch, missing):
    def fail_import(name):
        raise ModuleNotFoundError(name=missing)

    monkeypatch.setattr(recipe_modules, "import_module", fail_import)
    if missing == "soundfile":
        with pytest.raises(ModuleNotFoundError) as error:
            recipe_modules.stage("whisper.v1", "compare")
        assert error.value.name == "soundfile"
    else:
        with pytest.raises(Fault) as error:
            recipe_modules.stage("whisper.v1", "compare")
        assert error.value.code == "NEEDS_ADAPTER"
        assert "inferenced-recipe-whisper" in error.value.message


def test_whisper_uses_its_own_fixtures_and_accepts_an_override(tmp_path):
    pack = pytest.importorskip("inferenced_recipe_whisper")
    assert pack.fixture_directory(tmp_path) == tmp_path
    fixtures = pack.fixture_directory()
    assert fixtures.parent.name == "inferenced_recipe_whisper"
    assert {p.name for p in fixtures.glob("*.wav")} == {
        "silence.wav", "speech-0.wav", "speech-1.wav", "speech-es.wav", "speech-fr.wav"
    }
    assert (fixtures / "whisper-cases.json").is_file()

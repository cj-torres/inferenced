from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import hashlib
import json
import os
from pathlib import Path
import threading
import zipfile

import pytest

install = pytest.importorskip("hf_infget.runtime_install")


def make_wheel(wheelhouse, package, version, extras=()):
    normalized = package.replace("-", "_")
    wheel = wheelhouse / f"{normalized}-{version}-py3-none-any.whl"
    prefix = f"{normalized}-{version}.dist-info"
    fields = f"Metadata-Version: 2.1\nName: {package}\nVersion: {version}\n"
    files = {
        normalized + "/__init__.py": "",
        prefix + "/METADATA": fields + "".join(f"Provides-Extra: {extra}\n" for extra in extras),
        prefix + "/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    files[prefix + "/RECORD"] = "\n".join(f"{name},," for name in [*files, prefix + "/RECORD"]) + "\n"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, value in files.items():
            archive.writestr(name, value)
    return wheel


def test_complete_local_wheelhouse_provisions_only_requested_environments(tmp_path, monkeypatch):
    # A developer's checkout may advertise unrelated, unsatisfied dependencies.
    parent_metadata = tmp_path / "checkout" / "example_checkout-1.dist-info"
    parent_metadata.mkdir(parents=True)
    (parent_metadata / "METADATA").write_text("Metadata-Version: 2.1\nName: example-checkout\nVersion: 1\nRequires-Dist: absent-checkout-dependency\n")
    monkeypatch.setenv("PYTHONPATH", str(parent_metadata.parent))
    # Minimal wheels exercise pip and relocation-sensitive venv paths in CI.
    wheelhouse = tmp_path / "wheelhouse"
    wheelhouse.mkdir()
    make_wheel(wheelhouse, "inferenced-recipe-siglip2", install.VERSION, ("serve", "reference"))
    make_wheel(wheelhouse, "torch", "2.11.0+cpu")
    make_wheel(wheelhouse, "torchvision", "0.26.0+cpu")
    monkeypatch.setenv("PIP_NO_INDEX", "1")
    monkeypatch.setattr(install, "ROLE_PROBE", """
import importlib.metadata as m, importlib.util as u, sys
assert m.version('inferenced-recipe-siglip2') == sys.argv[3]
assert (u.find_spec('torch') is not None) == (sys.argv[2] == 'reference')
""")
    root = tmp_path / "recipes"
    previous = os.umask(0o002)
    try:
        result = install.ensure_recipe("siglip2", root, wheelhouse)
    finally:
        os.umask(previous)
    expected = {"schema_version": 1, "version": install.VERSION, "pack": "siglip2"}
    assert json.loads((result / "ready.json").read_text()) == expected
    assert ((result / "ready.json").stat().st_mode & 0o022) == 0
    assert not (result / ".installing.json").exists()
    monkeypatch.setattr(install, "github_wheel", lambda *args: pytest.fail("unexpected network"))
    assert install.ensure_recipe("siglip2", root) == result
    assert {p.name for p in root.iterdir() if p.is_dir()} == {"siglip2"}


def test_failed_owned_install_can_resume_and_concurrent_call_reuses_ready_result(tmp_path, monkeypatch):
    root = tmp_path / "recipes"
    wheelhouse = tmp_path / "wheels"
    wheelhouse.mkdir()
    make_wheel(wheelhouse, "inferenced-recipe-siglip2", install.VERSION)
    calls = []
    started = threading.Event()
    finish = threading.Event()

    def provision(pack, directory, wheel, source):
        calls.append(pack)
        partial = directory / "serve"
        if len(calls) == 1:
            partial.mkdir(mode=0o700)
            (partial / "partial").touch()
            raise install.Fault("RECIPE_UNAVAILABLE", "failed")
        assert not partial.exists()
        started.set()
        assert finish.wait(timeout=15)
        for role in ("serve", "reference"):
            directory_role = directory / role
            (directory_role / "bin").mkdir(parents=True)
            (directory_role / "pyvenv.cfg").touch(mode=0o600)
            (directory_role / "bin/python").touch(mode=0o700)
            directory_role.chmod(0o700)
            (directory_role / "bin").chmod(0o700)

    monkeypatch.setattr(install, "provision", provision)
    with pytest.raises(install.Fault, match="failed"):
        install.ensure_recipe("siglip2", root, wheelhouse)
    assert not (root / "siglip2/ready.json").exists()
    with ThreadPoolExecutor(max_workers=2) as threads:
        first = threads.submit(install.ensure_recipe, "siglip2", root, wheelhouse)
        assert started.wait(timeout=15)
        second = threads.submit(install.ensure_recipe, "siglip2", root, wheelhouse)
        finish.set()
        assert first.result() == second.result()
    assert calls == ["siglip2", "siglip2"]


def test_unmanaged_or_symlinked_destinations_are_preserved(tmp_path):
    with pytest.raises(install.Fault, match="Unknown recipe"):
        install.ensure_recipe("../other", tmp_path)
    user_dir = tmp_path / "siglip2"
    user_dir.mkdir(mode=0o700)
    user_file = user_dir / "notes"
    user_file.write_text("keep")
    with pytest.raises(install.Fault, match="Keeping an existing"):
        install.ensure_recipe("siglip2", tmp_path)
    (tmp_path / "whisper").symlink_to(user_dir)
    with pytest.raises(install.Fault, match="directories must be"):
        install.ensure_recipe("whisper", tmp_path)
    assert user_file.read_text() == "keep"


def test_github_release_integrity(tmp_path, monkeypatch):
    content = b"test wheel"
    filename = f"inferenced_recipe_siglip2-{install.VERSION}-py3-none-any.whl"
    asset = {"name": filename, "digest": "sha256:" + hashlib.sha256(content).hexdigest(), "size": len(content)}
    release = {"tag_name": "v" + install.VERSION, "draft": False, "assets": [asset]}

    def fetch(url, timeout):
        if not isinstance(url, str):
            assert url.full_url.endswith("/releases/tags/" + release["tag_name"])
            return BytesIO(json.dumps(release).encode())
        assert url == f"https://github.com/cj-torres/inferenced/releases/download/v{install.VERSION}/{filename}"
        return BytesIO(content)

    monkeypatch.setattr(install, "urlopen", fetch)
    assert install.github_wheel("siglip2", tmp_path).read_bytes() == content
    asset["digest"] = "sha256:" + "0" * 64
    with pytest.raises(install.Fault, match="does not match"):
        install.github_wheel("siglip2", tmp_path)


def test_text_workers_only_probe_dependencies_for_their_role():
    serving = set(install.role_modules("text_embedding", "serve"))
    reference = set(install.role_modules("text_embedding", "reference"))
    assert {"onnxruntime", "tokenizers", "jsonschema"} <= serving
    assert {"torch", "transformers"} <= reference
    assert not {"torch", "transformers"}.intersection(serving)
    assert not {"PIL.Image", "torchvision", "onnxscript", "soundfile"}.intersection(serving | reference)


def test_gte_provisions_two_private_roles_from_the_shared_text_wheel(tmp_path, monkeypatch):
    wheelhouse = tmp_path / "wheels"
    wheelhouse.mkdir()
    make_wheel(wheelhouse, "inferenced-recipe-text-embedding", install.VERSION, ("serve", "reference", "gte-reference"))
    make_wheel(wheelhouse, "torch", "2.11.0+cpu")
    monkeypatch.setenv("PIP_NO_INDEX", "1")
    monkeypatch.setattr(install, "ROLE_PROBE", """
from importlib import metadata, util
from pathlib import Path
import sys
runtime = Path(sys.prefix)
assert sys.argv[1] == 'text_embedding'
expected = 'gte-reference' if runtime.parent.name == 'gte_embedding' else 'reference'
assert sys.argv[2] == ('serve' if runtime.name == 'serve' else expected)
assert (util.find_spec('torch') is not None) == (runtime.name == 'reference')
assert metadata.version('inferenced-recipe-text-embedding') == sys.argv[3]
""")
    root = tmp_path / "recipes"
    default = install.ensure_recipe("text_embedding", root, wheelhouse)
    gte = install.ensure_recipe("gte_embedding", root, wheelhouse)
    for directory in [default, gte]:
        assert json.loads((directory / "ready.json").read_text())["pack"] == directory.name
    assert default != gte
    for role in ["serve", "reference"]:
        assert not (default / role / "bin/python").samefile(gte / role / "bin/python")


def test_faster_whisper_adds_original_reference_only():
    assert install.SHARED_WHEELS['faster_whisper'] == 'whisper'
    assert install.REFERENCE_EXTRAS.get('whisper', 'reference') == 'reference'
    assert install.REFERENCE_EXTRAS['faster_whisper'] == 'ct2-reference'
    extra_modules = {'ctranslate2','faster_whisper.feature_extractor'}
    assert extra_modules <= set(install.role_modules('faster_whisper','reference'))
    assert not extra_modules.intersection(install.role_modules('faster_whisper','serve'))
    assert not extra_modules.intersection(install.role_modules('whisper','reference'))

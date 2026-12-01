import asyncio
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import venv

import pytest

from system_inference.appliance.native import NativePool
from system_inference.appliance.recipe_runtime import PACK_FOR_RECIPE, PACK_VERSION, RecipeRuntimes
from system_inference.protocol import Fault


def create_pack(root, name):
    path = root / name
    path.mkdir(mode=0o700)
    for role_name in ('serve', 'reference'):
        role = path / role_name
        venv.EnvBuilder().create(role)
        role.chmod(0o700)
        (role / 'bin').chmod(0o755)
        (role / 'pyvenv.cfg').chmod(0o600)
    return path / 'ready.json'


def publish(marker):
    tmp = marker.with_suffix('.tmp')
    tmp.write_text(json.dumps({'schema_version': 1, 'pack': marker.parent.name, 'version': PACK_VERSION}))
    tmp.chmod(0o600)
    tmp.replace(marker)


@pytest.mark.parametrize('recipe,pack', PACK_FOR_RECIPE.items())
def test_worker_roles_become_available_after_publication(tmp_path, recipe, pack):
    serve = {'python': '/opt/old/bin/python', 'roots': ['/opt/old']}
    reference = {'python': '/opt/reference/bin/python', 'roots': ['/opt/reference']}
    runtimes = RecipeRuntimes({'recipe_root': str(tmp_path), 'natural_runtime': serve, 'reference_runtime': reference})
    marker = create_pack(tmp_path, pack)
    assert runtimes.select(recipe) == (None, serve, reference)
    assert runtimes.installed() == []
    publish(marker)
    generation, active, exporter = runtimes.select(recipe)
    assert active['python'] == str(tmp_path / pack / 'serve/bin/python')
    assert exporter['python'] == str(tmp_path / pack / 'reference/bin/python')
    assert runtimes.installed() == [pack]
    publish(marker)
    assert runtimes.select(recipe)[0] != generation
    assert runtimes.select('siglip2.v1') == (None, serve, reference)


def test_incomplete_and_replaced_paths_never_launch(tmp_path):
    runtimes = RecipeRuntimes({'recipe_root': str(tmp_path)})
    marker = create_pack(tmp_path, 'siglip2')
    publish(marker)
    marker.chmod(0o622)
    with pytest.raises(Fault, match='private to writes'):
        runtimes.select('siglip2-pillow.v1')
    marker.chmod(0o600)
    (marker.parent / 'serve').rename(tmp_path / 'untrusted')
    (marker.parent / 'serve').symlink_to(tmp_path / 'untrusted', target_is_directory=True)
    assert runtimes.installed() == []
    with pytest.raises(Fault):
        runtimes.select('siglip2-pillow.v1')
    assert runtimes.select('../../tmp')[1]['python'] == sys.executable


def test_newly_installed_worker_invalidates_runtime_cache(tmp_path, monkeypatch):
    root = tmp_path / 'recipes'
    root.mkdir(mode=0o700)
    options = {'recipe_root': str(root), 'state_dir': str(tmp_path)}
    pool = NativePool(SimpleNamespace(options=options, broker=SimpleNamespace()))
    used = []

    async def probe(pool, job, module, arguments, *, runtime, **kw):
        used.append(runtime['python'])
        Path(arguments[-1]).write_text(json.dumps({'runtime': len(used)}))

    monkeypatch.setattr('system_inference.appliance.stages.run', probe)

    async def exercise():
        recipe = 'siglip2-pillow.v1'
        assert await pool.runtime_build(recipe) == {'runtime': 1}
        marker = create_pack(root, 'siglip2')
        publish(marker)
        assert await pool.runtime_build(recipe) == {'runtime': 2}
        assert await pool.runtime_build(recipe) == {'runtime': 2}
    asyncio.run(exercise())
    assert used == [sys.executable, str(root / 'siglip2/serve/bin/python')]



def test_default_recipe_root_keeps_release_environments_independent(tmp_path, monkeypatch):
    from inference_client.packages import default_recipe_root
    monkeypatch.setenv('XDG_DATA_HOME', str(tmp_path))
    expected = tmp_path / 'inferenced' / 'recipes' / ('v' + PACK_VERSION)
    assert RecipeRuntimes({}).root == expected == default_recipe_root(PACK_VERSION)
    assert default_recipe_root('old-release') != expected

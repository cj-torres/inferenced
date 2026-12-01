"""Resolve optional, operator-installed recipe workers without executing package code."""
import json
import os
from pathlib import Path
import stat
import sys

from inference_client.packages import default_recipe_root

from . import whisper_models
from . import florence, clap, ctc_asr, visual_models
from ..protocol import Fault

from . import text_rerankers
from .causal_lm import IDS as CAUSAL_LMS
from .masked_lm import IDS as MASKED_LMS
from .text_encoders import IDS as TEXT_ENCODERS

PACK_VERSION = '0.4.2rc5'
PACK_FOR_RECIPE = {**dict.fromkeys(ctc_asr.IDS, 'ctc_asr'), florence.ID: 'florence2', clap.ID: 'clap', **dict.fromkeys((*visual_models.IDS,*visual_models.IMAGE_IDS), 'siglip2'), **dict.fromkeys(CAUSAL_LMS, 'causal_lm'), **dict.fromkeys(MASKED_LMS, 'masked_lm'), **dict.fromkeys((*TEXT_ENCODERS, *text_rerankers.IDS), 'text_embedding'), 'siglip2-pillow.v1': 'siglip2', 'qwen3vl.v1': 'qwen3vl', 'whisper.v1': 'whisper'}
PACK_FOR_RECIPE[whisper_models.CT2_ID] = 'faster_whisper'
PACK_FOR_RECIPE['gte-multilingual-base.v1'] = 'gte_embedding'


def private_path(path, *, directory=False):
    info = path.lstat()
    correct_type = stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)
    if not correct_type or info.st_uid != os.geteuid() or info.st_mode & 0o022:
        raise Fault('UNAUTHORIZED', 'Managed recipe paths must be owned by the service user and private to writes')
    return info


def role_runtime(path):
    private_path(path, directory=True)
    private_path(path / 'bin', directory=True)
    config = path / 'pyvenv.cfg'
    if private_path(config).st_size > 16384:
        raise Fault('BACKEND_UNAVAILABLE', 'Invalid managed recipe Python configuration')
    fields = dict(line.split(' = ', 1) for line in config.read_text().splitlines() if ' = ' in line)
    home = Path(fields.get('home', ''))
    version = fields.get('version', '').split('.')
    if not home.is_absolute() or home.name != 'bin' or len(version) < 2 or not all(v.isdecimal() for v in version[:2]):
        raise Fault('BACKEND_UNAVAILABLE', 'Invalid managed recipe Python base')
    base = home.parent.resolve(strict=True)
    if base in (Path('/'), Path.home()) or not (base / 'lib' / f'python{version[0]}.{version[1]}' / 'os.py').is_file():
        raise Fault('BACKEND_UNAVAILABLE', 'Managed recipe Python standard library is missing')
    base_stat = base.stat()
    if (not base.is_relative_to('/usr') and base_stat.st_uid not in (0, os.geteuid())) or base_stat.st_mode & 0o022:
        raise Fault('UNAUTHORIZED', 'Managed recipe base Python is writable by other users')
    python = path / 'bin/python'
    target = python.resolve(strict=True)
    if not (target.is_relative_to(path / 'bin') or target.is_relative_to(base / 'bin')):
        raise Fault('UNAUTHORIZED', 'Managed recipe interpreter is outside its Python installation')
    info = target.stat()
    trusted_owner = target.is_relative_to('/usr') or info.st_uid in (0, os.geteuid())
    if not stat.S_ISREG(info.st_mode) or not trusted_owner or info.st_mode & 0o022 or not os.access(target, os.X_OK):
        raise Fault('UNAUTHORIZED', 'Invalid managed recipe interpreter')
    # System Python lives in /usr, already mounted in each worker. An independently
    # installed CPython needs its own prefix for its standard library and extensions.
    roots = [str(path)] if base.is_relative_to('/usr') else [str(base), str(path)]
    return {'python': str(python), 'roots': roots}


class RecipeRuntimes:
    def __init__(self, options):
        configured = options.get('recipe_root', str(default_recipe_root(PACK_VERSION)))
        if not isinstance(configured, str) or '\x00' in configured or not Path(configured).is_absolute() or '..' in Path(configured).parts:
            raise Fault('PROTOCOL_ERROR', 'recipe_root must be an absolute local path')
        self.root = Path(configured)
        self.default = options.get('natural_runtime', {'python': sys.executable, 'roots': [sys.prefix]})
        self.reference = options.get('reference_runtime')

    def _managed(self, recipe):
        pack = PACK_FOR_RECIPE.get(recipe)
        if pack is None:
            return None
        directory = self.root / pack
        marker = directory / 'ready.json'
        try:
            # Check every managed directory before following children; unready packs
            # never become executable merely because a partial venv exists.
            private_path(self.root, directory=True)
            private_path(directory, directory=True)
            info = private_path(marker)
        except FileNotFoundError:
            return None
        except OSError as error:
            raise Fault('BACKEND_UNAVAILABLE', 'Cannot inspect the managed recipe installation') from error
        if info.st_size > 4096:
            raise Fault('BACKEND_UNAVAILABLE', 'Invalid managed recipe readiness record')
        try:
            ready = json.loads(marker.read_bytes())
            if ready != {'schema_version': 1, 'pack': pack, 'version': PACK_VERSION}:
                raise Fault('BACKEND_UNAVAILABLE', 'Managed recipe version differs from this service')
            return (info.st_dev, info.st_ino, info.st_mtime_ns), role_runtime(directory/'serve'), role_runtime(directory/'reference')
        except (OSError, ValueError) as error:
            raise Fault('BACKEND_UNAVAILABLE', 'Managed recipe installation is incomplete') from error

    def select(self, recipe):
        managed = self._managed(recipe)
        if managed is not None:
            return managed
        return None, self.default, self.reference

    def installed(self):
        available = set()
        for recipe, pack in PACK_FOR_RECIPE.items():
            try:
                if self._managed(recipe) is not None:
                    available.add(pack)
            except Fault:
                # An unusable installation can be repaired through the installer.
                continue
        return sorted(available)

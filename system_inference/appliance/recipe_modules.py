"""Static dispatch for reviewed model-class implementations in the worker interpreter."""
from importlib import import_module
from .text_encoders import IDS as TEXT_ENCODERS

from ..protocol import Fault


def pack_name(recipe):
    packs = {**dict.fromkeys(TEXT_ENCODERS, 'text_embedding'), 'siglip2.v1': 'siglip2', 'siglip2-pillow.v1': 'siglip2',
             'qwen3vl.v1': 'qwen3vl', 'whisper.v1': 'whisper'}
    try:
        return packs[recipe]
    except KeyError:
        raise Fault('NEEDS_ADAPTER', 'Unknown model class') from None


def stage(recipe, module):
    pack = pack_name(recipe)
    package = 'inferenced_recipe_' + pack
    try:
        return import_module(f'{package}.{module}')
    except ModuleNotFoundError as error:
        if error.name == package:
            raise Fault('NEEDS_ADAPTER', f"Install inferenced-recipe-{pack.replace('_','-')} in this worker environment") from error
        raise

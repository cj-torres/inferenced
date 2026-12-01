"""Static dispatch for reviewed model-class implementations in the worker interpreter."""
from importlib import import_module
from . import whisper_models
from . import florence, clap, ctc_asr, visual_models
from . import text_rerankers
from .causal_lm import IDS as CAUSAL_LMS, T5_ID
from .masked_lm import IDS as MASKED_LMS
from .text_encoders import IDS as TEXT_ENCODERS

from ..protocol import Fault


def pack_name(recipe):
    packs = {**dict.fromkeys(ctc_asr.IDS, 'ctc_asr'), florence.ID: 'florence2', clap.ID: 'clap', **dict.fromkeys((*visual_models.IDS,*visual_models.IMAGE_IDS), 'siglip2'), **dict.fromkeys(CAUSAL_LMS, 'causal_lm'), **dict.fromkeys(MASKED_LMS, 'masked_lm'), **dict.fromkeys((*TEXT_ENCODERS, *text_rerankers.IDS), 'text_embedding'), 'siglip2.v1': 'siglip2', 'siglip2-pillow.v1': 'siglip2',
             'qwen3vl.v1': 'qwen3vl', **dict.fromkeys(whisper_models.IDS, 'whisper')}
    try:
        return packs[recipe]
    except KeyError:
        raise Fault('NEEDS_ADAPTER', 'Unknown model class') from None


def stage(recipe, module):
    pack = pack_name(recipe)
    package = 'inferenced_recipe_' + pack
    if recipe == T5_ID and module == 'pipeline':
        module = 't5_pipeline'
    if recipe in visual_models.IMAGE_IDS and module in ('pipeline', 'reference', 'compare'):
        module = 'image_' + module
    if recipe in visual_models.IDS and module in ('pipeline', 'reference', 'compare'):
        module = 'clip_' + module
    if recipe in text_rerankers.IDS and module in ('pipeline', 'reference', 'compare'):
        module = 'reranker_' + module
    try:
        return import_module(f'{package}.{module}')
    except ModuleNotFoundError as error:
        if error.name == package:
            raise Fault('NEEDS_ADAPTER', f"Install inferenced-recipe-{pack.replace('_','-')} in this worker environment") from error
        raise

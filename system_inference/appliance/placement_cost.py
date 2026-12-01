"""Conservative, explicit workload scaling of complete reference pipelines."""
import math
from . import whisper_models
from . import visual_models
from .recipes import SIGLIP_RECIPES
from .text_encoders import IDS as TEXT_ENCODERS
from .text_rerankers import IDS as RERANKERS


def inference_cost(model,variant,workload=None):
    base=variant['performance']['inference_ms']
    if not workload:return base
    recipe=model.get('recipe')
    if recipe in (*SIGLIP_RECIPES, *visual_models.IDS):return base*max(1,workload['candidates'] if model['task']=='scoring' else workload['items'])
    if recipe in visual_models.IMAGE_IDS:return base*max(1,workload['items'])
    if recipe in TEXT_ENCODERS:return base*max(1,workload['items'])
    if recipe in RERANKERS:return base*max(1,workload['candidates'])
    if recipe in whisper_models.IDS:
        seconds=sum(p['seconds'] for p in workload['media'] if p['type']=='audio')
        # Every window runs the fixed encoder. Decoder growth is estimated from
        # duration; source decode and processor costs are in the measured base.
        return base*max(1,math.ceil(seconds/30))*max(1,min(seconds,30)/8)
    if recipe=='qwen3vl.v1':
        tokens=workload['text_bytes']/3+sum(64 if p['type']=='image' else 128 for p in workload['media'])
        scale=max(1,tokens/160)*max(1,workload['items'])
        if model['task']=='generation':scale*=max(1,workload['max_new_tokens']/16)
        return base*scale
    return base

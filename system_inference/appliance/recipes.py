"""Installed declarative model recipes. No acquisition or execution imports."""
from . import visual_models
from .text_encoders import PROFILES as EMBEDDING_PROFILES
from . import whisper_models
from . import text_rerankers

from . import florence, clap, ctc_asr
from .causal_lm import specifications as causal_specifications
from .masked_lm import specifications as masked_specifications

SIGLIP_RECIPES = ('siglip2.v1', 'siglip2-pillow.v1')

RECIPES={
 'siglip2':{'source':'google/siglip2-base-patch16-224','export':'onnx-community/siglip2-base-patch16-224-ONNX',
            'recipe':'siglip2.v1','settings':{'image_size':224,'max_tokens':64,'image_backend':'torchvision'},
            'networks':{'model':'onnx/model.onnx'},'tasks':['embedding','scoring'],'memory_bytes':6*1024**3,'device_memory_bytes':4*1024**3},
 'whisper':{'source':'openai/whisper-large-v3-turbo','export':'onnx-community/whisper-large-v3-turbo',
            'recipe':'whisper.v1','settings':{'sample_rate':16000,'window_seconds':30,'max_output_tokens':444},
            'networks':{'encoder':'onnx/encoder_model.onnx','decoder':'onnx/decoder_model_merged.onnx'},'tasks':['transcription'],
            'memory_bytes':10*1024**3,'device_memory_bytes':8*1024**3},
 'qwen-embedding':{'source':'Qwen/Qwen3-VL-Embedding-2B','export':None,'recipe':'qwen3vl.v1',
        'settings':{'image_size':256,'resize':'bicubic_white_letterbox_v1','video_frames':4,'video_sampling':'uniform_midpoints_v1','max_input_tokens':1024,'max_output_tokens':128,'instruction':"Represent the user's input.",'pooling':'last_token','normalization':'l2'},
        'networks':{'vision':'onnx/vision.onnx','embedding':'onnx/embedding.onnx','output':'onnx/output.onnx',**{f'decoder_{i}':f'onnx/decoder_{i}.onnx' for i in range(7)}},
        'tasks':['embedding'],'memory_bytes':18*1024**3,'device_memory_bytes':12*1024**3},
 'qwen-generation':{'source':'Qwen/Qwen3-VL-2B-Instruct','export':None,'recipe':'qwen3vl.v1',
        'settings':{'image_size':256,'resize':'bicubic_white_letterbox_v1','video_frames':4,'video_sampling':'uniform_midpoints_v1','max_input_tokens':1024,'max_output_tokens':128,'decoding':'greedy'},
        'networks':{'vision':'onnx/vision.onnx','embedding':'onnx/embedding.onnx','output':'onnx/output.onnx',**{f'decoder_{i}':f'onnx/decoder_{i}.onnx' for i in range(7)}},
        'tasks':['generation'],'memory_bytes':18*1024**3,'device_memory_bytes':12*1024**3},
}
RECIPES.update(ctc_asr.specifications())
RECIPES[florence.KIND] = florence.SPEC
RECIPES[clap.KIND] = clap.SPEC
RECIPES.update(causal_specifications())
RECIPES.update(masked_specifications())
RECIPES['siglip2-pillow'] = {
    **RECIPES['siglip2'], 'recipe': 'siglip2-pillow.v1',
    'settings': {**RECIPES['siglip2']['settings'], 'image_backend': 'pillow'},
}


for kind, source, pooling, limit, prefix in (
    ('minilm-mean', 'sentence-transformers/all-MiniLM-L6-v2', 'mean', 256, ''),
    ('bge-cls', 'BAAI/bge-small-en-v1.5', 'cls', 512, 'Represent this sentence for searching relevant passages: '),
):
    RECIPES[kind] = {
        'source': source, 'export': None, 'recipe': kind + '.v1', 'tasks': ['embedding'],
        'settings': {'pooling': pooling, 'normalization': 'l2', 'max_input_tokens': limit,
                     'dimension': 384, 'query_prefix': prefix},
        'networks': {'model': 'onnx/model.onnx'}, 'targets': ['cpu'],
        'memory_bytes': 2 * 1024**3, 'device_memory_bytes': 0, 'preparation_memory_bytes': 5 * 1024**3,
    }

for kind, profile in EMBEDDING_PROFILES.items():
    dimension = profile['settings']['dimension']
    RECIPES[kind] = {
        'source': profile['source'], 'export': None, 'recipe': kind + '.v1', 'tasks': ['embedding'],
        'settings': profile['settings'], 'networks': {'model': 'onnx/model.onnx'}, 'targets': ['cpu'],
        'memory_bytes': (6 if dimension >= 1024 else 3) * 1024**3, 'device_memory_bytes': 0,
        'preparation_memory_bytes': (9 if dimension >= 1024 else 5) * 1024**3,
    }

for kind in text_rerankers.KINDS:
    large = kind == text_rerankers.BGE
    RECIPES[kind] = {
        'source': text_rerankers.REPOSITORIES[kind], 'export': None, 'recipe': kind + '.v1',
        'tasks': ['scoring'], 'targets': ['cpu'], 'networks': {'model':'onnx/model.onnx'},
        'settings': {'max_pair_tokens':512, 'score':'relevance_logit', 'truncation':'longest_first'},
        'memory_bytes': (6 if large else 2) * 1024**3, 'device_memory_bytes': 0,
        'preparation_memory_bytes': (10 if large else 5) * 1024**3,
    }

for kind in whisper_models.PINNED:
    RECIPES[kind] = {
        **RECIPES['whisper'], 'source':('Systran/faster-whisper-small' if kind == whisper_models.CT2 else 'openai/' + kind), 'export':None, 'targets':['cpu'],
        'settings':{**RECIPES['whisper']['settings'], 'max_output_tokens':256, 'on_token_limit':'truncate'},
        'networks': {'encoder':'onnx/encoder_model.onnx', 'decoder_prefill':'onnx/decoder_prefill.onnx',
                     'decoder_cached':'onnx/decoder_cached.onnx'},
        'memory_bytes': (3 if kind == 'whisper-base' else 5) * 1024**3,
        'preparation_memory_bytes': (6 if kind == 'whisper-base' else 10) * 1024**3, 'device_memory_bytes':0,
    }

RECIPES[whisper_models.CT2]['recipe'] = whisper_models.CT2_ID
RECIPES[whisper_models.CT2]['settings']['source_format'] = 'ctranslate2-whisper-v6'


for kind in visual_models.CLIP_KINDS:
    clip = visual_models.PROFILES[kind]
    RECIPES[kind] = {
        'source':clip['repository'], 'export':None, 'recipe':kind + '.v1', 'tasks':['scoring','embedding'],
        'settings':{'image_size':224,'max_tokens':77,'dimension':clip['dimension'],'image_backend':'pillow',
                    'normalization':'l2','score':'clip_scaled_cosine'},
        'targets':['cpu'], 'networks':{'image':'onnx/image.onnx','text':'onnx/text.onnx'},
        'memory_bytes': (5 if kind == 'clip-large-p14' else 3) * 1024**3, 'device_memory_bytes':0,
        'preparation_memory_bytes': (10 if kind == 'clip-large-p14' else 6) * 1024**3,
    }

for kind, vision in visual_models.IMAGE_PROFILES.items():
    classify = kind == 'vit-imagenet'
    RECIPES[kind] = {
        'source':vision['repository'], 'export':None, 'recipe':kind+'.v1', 'targets':['cpu'],
        'tasks':['scoring' if classify else 'embedding'], 'networks':{'image':'onnx/image.onnx'},
        'settings':{'image_size':224, 'image_backend':'pillow', **({'score':'imagenet_class_logit'} if classify else
                    {'dimension':768,'pooling':'cls','normalization':'l2'})},
        'memory_bytes':3*1024**3, 'device_memory_bytes':0, 'preparation_memory_bytes':6*1024**3,
    }

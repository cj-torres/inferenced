"""Installed declarative model recipes. No acquisition or execution imports."""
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

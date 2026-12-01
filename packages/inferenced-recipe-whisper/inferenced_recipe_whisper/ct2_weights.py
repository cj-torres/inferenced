"""Reconstruct the pinned Whisper small weights from CTranslate2's v6 WhisperSpec."""
import hashlib
import struct
from pathlib import Path

from system_inference.appliance.whisper_models import CT2_WEIGHT


def read_weights(path):
    import numpy as np
    import torch
    with path.open('rb') as file:
        if hashlib.file_digest(file, 'sha256').hexdigest() != CT2_WEIGHT:
            raise ValueError('Unrecognized CTranslate2 checkpoint')
        file.seek(0)

        def integer(code):
            return struct.unpack('<'+code, file.read(struct.calcsize('<'+code)))[0]

        def string():
            return file.read(integer('H')).removesuffix(b'\0').decode()

        if (integer('I'), string(), integer('I')) != (6, 'WhisperSpec', 3):
            raise ValueError('Unrecognized WhisperSpec version')
        result = {}
        for _ in range(integer('I')):
            name = string()
            shape = tuple(integer('I') for _ in range(integer('B')))
            dtype, size = integer('B'), integer('I')
            data = file.read(size)
            if shape:
                if dtype != 4:
                    raise ValueError(f'Expected an FP16 parameter: {name}')
                array = np.frombuffer(data, dtype='<f2').reshape(shape).astype(np.float32)
                result[name] = torch.from_numpy(array)
        aliases = [(string(), string()) for _ in range(integer('I'))]
        if aliases != [('decoder/projection/weight','decoder/embeddings/weight')] or file.read(1):
            raise ValueError('Unexpected CTranslate2 parameter alias')
    return result


def recover(source):
    import torch
    from transformers import WhisperConfig, WhisperForConditionalGeneration
    config = WhisperConfig(d_model=768, encoder_layers=12, decoder_layers=12, encoder_attention_heads=12,
        decoder_attention_heads=12, encoder_ffn_dim=3072, decoder_ffn_dim=3072, vocab_size=51865,
        num_mel_bins=80, max_source_positions=1500, max_target_positions=448, decoder_start_token_id=50258,
        pad_token_id=50257, eos_token_id=50257, bos_token_id=50257, dropout=0.0)
    config._attn_implementation = 'eager'
    weights = read_weights(Path(source)/'model.bin')
    state = {}

    def linear(name,path):
        for attr in ('weight','bias'):
            state[name+'.'+attr] = weights.pop(path+'/'+attr)

    def norm(name,path):
        for attr,var in [('weight','gamma'),('bias','beta')]:
            state[name+'.'+attr] = weights.pop(path+'/'+var)

    def attention(name,path,cross):
        groups = [('q','k','v')] if not cross else [('q',),('k','v')]
        for idx, parts in enumerate(groups):
            for attr in ('weight','bias'):
                chunks = weights.pop(f'{path}/linear_{idx}/{attr}').chunk(len(parts), 0)
                for part, tensor in zip(parts,chunks,strict=True):
                    if part == 'k' and attr == 'bias':
                        if tensor.count_nonzero().item():
                            raise ValueError('Unexpected nonzero key attention bias')
                        continue
                    state[f'{name}.{part}_proj.{attr}'] = tensor
        linear(name+'.out_proj',path+'/linear_'+str(len(groups)))

    for role in ('encoder','decoder'):
        prefix = 'model.'+role
        state[prefix+'.embed_positions.weight'] = weights.pop(role+'/position_encodings/encodings')
        norm(prefix+'.layer_norm',role+'/layer_norm')
        for i in range(12):
            name,path = f'{prefix}.layers.{i}',f'{role}/layer_{i}'
            attention(name+'.self_attn',path+'/self_attention',False)
            norm(name+'.self_attn_layer_norm',path+'/self_attention/layer_norm')
            if role=='decoder':
                attention(name+'.encoder_attn',path+'/attention',True)
                norm(name+'.encoder_attn_layer_norm',path+'/attention/layer_norm')
            linear(name+'.fc1',path+'/ffn/linear_0')
            linear(name+'.fc2',path+'/ffn/linear_1')
            norm(name+'.final_layer_norm',path+'/ffn/layer_norm')
    for conv in ('conv1','conv2'):
        linear('model.encoder.'+conv,'encoder/'+conv)
    embeddings = weights.pop('decoder/embeddings/weight')
    state['model.decoder.embed_tokens.weight'] = state['proj_out.weight'] = embeddings
    if weights:
        raise ValueError('Unmapped CTranslate2 parameters: '+str(sorted(weights)))
    with torch.device('meta'):
        model = WhisperForConditionalGeneration(config)
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval()

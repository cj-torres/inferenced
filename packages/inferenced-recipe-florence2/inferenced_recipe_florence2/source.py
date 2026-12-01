"""Load all original DaViT/BART tensors into the built-in Florence implementation."""
import json


def remap(name):
    if name.startswith('language_model.model.'):
        return name.replace('language_model.model.', 'model.language_model.', 1)
    if name.startswith('vision_tower.'):
        name = name.replace('.channel_attn.norm.', '.norm1.').replace('.window_attn.norm.', '.norm1.')
        name = name.replace('.ffn.norm.', '.norm2.').replace('.fn.net.', '.').replace('.fn.dw.', '.').replace('.fn.', '.')
        if name.startswith('vision_tower.convs.'):
            name = name.replace('.proj.', '.conv.')
        return 'model.' + name
    key = name.replace('image_pos_embed.', 'image_position_embed.')
    return 'model.multi_modal_projector.' + ('image_projection.weight' if key == 'image_projection' else key)


def load(source):
    import torch
    from safetensors import safe_open
    from transformers import Florence2Config, Florence2ForConditionalGeneration

    raw = json.loads((source/'config.json').read_text())
    vision = raw['vision_config']
    config = Florence2Config(text_config={**raw['text_config'], 'model_type':'bart'}, vision_config={
        'embed_dim':vision['dim_embed'], 'depths':vision['depths'], 'num_heads':vision['num_heads'],
        'num_groups':vision['num_groups'], 'patch_size':vision['patch_size'], 'patch_stride':vision['patch_stride'],
        'patch_padding':vision['patch_padding'], 'patch_prenorm':vision['patch_prenorm'],
        'window_size':vision['window_size'], 'projection_dim':vision['projection_dim'],
        'max_position_embeddings':vision['image_pos_embed']['max_pos_embeddings'],
        'max_temporal_embeddings':vision['visual_temporal_embedding']['max_temporal_embeddings'],
    }, image_token_id=raw['vocab_size'], attn_implementation='eager')
    config.text_config._attn_implementation = 'eager'
    config.vision_config._attn_implementation = 'eager'
    model = Florence2ForConditionalGeneration(config)
    weights = {}
    with safe_open(source/'model.safetensors', framework='pt') as tensors:
        for name in tensors.keys():
            value = tensors.get_tensor(name)
            if name == 'language_model.final_logits_bias':
                if torch.count_nonzero(value) or value.shape != (1, config.text_config.vocab_size):
                    raise ValueError('Florence language head has an unsupported output bias')
                continue
            key = remap(name)
            if key in weights:
                raise ValueError('Duplicate Florence checkpoint mapping')
            weights[key] = value.T if name == 'image_projection' else value
    shared = weights['model.language_model.shared.weight']
    for key in ('model.language_model.encoder.embed_tokens.weight', 'model.language_model.decoder.embed_tokens.weight',
                'lm_head.weight'):
        weights[key] = shared
    model.load_state_dict(weights, strict=True)
    return model.eval()

"""Reviewed sentence-transformer contracts understood by the offline planner."""
import hashlib
import json
from pathlib import Path

from ..protocol import Fault
from ..registry import canonical

PROFILES = json.loads((Path(__file__).parent / 'data/text-encoder-profiles.json').read_text())
KINDS = ('minilm-mean', 'bge-cls', *PROFILES)
IDS = tuple(kind + '.v1' for kind in KINDS)
LAYOUT_FILES = ('modules.json', '1_Pooling/config.json', 'sentence_bert_config.json')
PROCESSOR_FILES = (*LAYOUT_FILES, 'config.json', 'config_sentence_transformers.json',
                   'tokenizer_config.json', 'tokenizer.json', 'special_tokens_map.json', 'vocab.txt')
# Verified upstream safetensors digests. An unrelated encoder can have the same
# dimensions and pooling layout, but its weights may implement a different task.
WEIGHTS = {
    'minilm-mean': '53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db',
    'bge-cls': '3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad',
    **{kind: profile['weights_sha256'] for kind, profile in PROFILES.items() if 'weights_sha256' in profile},
}


def processor_files(kind):
    return tuple(PROFILES[kind]['processor_sha256']) if kind in PROFILES else PROCESSOR_FILES


def layout_files(kind):
    return PROFILES.get(kind, {}).get('layout_files', LAYOUT_FILES)


def weight_file(kind):
    return PROFILES.get(kind, {}).get('weight_file', 'model.safetensors')


def published_graphs(kind):
    return PROFILES.get(kind, {}).get('graphs', {})


def check_assets(kind, digests):
    """Bind the upstream tokenizer and published graph bytes to the reviewed profile."""
    if kind in PROFILES:
        expected = {**PROFILES[kind]['processor_sha256'], **published_graphs(kind)}
        if any(digests.get(name) != digest for name, digest in expected.items()):
            raise Fault('NEEDS_ADAPTER', 'The tokenizer, configuration or ONNX graph differs from the reviewed checkpoint')


def known_profile(config, recipe_id=None):
    fingerprint = hashlib.sha256(canonical(config)).hexdigest()
    candidates = [kind for kind, profile in PROFILES.items() if profile['config_digest'] == fingerprint]
    if len(candidates) < 2:
        return next(iter(candidates), None)
    for kind in candidates:
        if recipe_id == kind + '.v1':
            return kind
    raise Fault('NEEDS_ADAPTER', 'Several reviewed embedding checkpoints share this configuration; select a recipe_id')


def encoder_kind(config, recipe_id=None):
    kind = known_profile(config, recipe_id)
    if kind:
        return kind
    expected = {'model_type': 'bert', 'architectures': ['BertModel'], 'hidden_size': 384,
                'num_attention_heads': 12, 'intermediate_size': 1536, 'vocab_size': 30522,
                'max_position_embeddings': 512, 'type_vocab_size': 2, 'hidden_act': 'gelu',
                'position_embedding_type': 'absolute', 'pad_token_id': 0}
    if any(config.get(key) != value for key, value in expected.items()) or 'auto_map' in config:
        raise Fault('NEEDS_ADAPTER', 'No reviewed text embedding recipe for this BERT architecture')
    if config.get('num_hidden_layers') == 6:
        return 'minilm-mean'
    if config.get('num_hidden_layers') == 12:
        return 'bge-cls'
    raise Fault('NEEDS_ADAPTER', 'No reviewed text embedding recipe for this encoder depth')


def check_layout(kind, *layout):
    if kind in PROFILES:
        fingerprint = hashlib.sha256(canonical(layout)).hexdigest()
        if fingerprint != PROFILES[kind]['layout_digest']:
            raise Fault('NEEDS_ADAPTER', 'Sentence-transformer modules, pooling or sequence settings differ from the reviewed encoder')
        return
    modules, pooling, sequence = layout
    stages = [('Transformer', ''), ('Pooling', '1_Pooling'), ('Normalize', '2_Normalize')]
    expected = [{'idx': i, 'name': str(i), 'path': path, 'type': 'sentence_transformers.models.' + name}
                for i, (name, path) in enumerate(stages)]
    cls = kind == 'bge-cls'
    pool = {'word_embedding_dimension': 384, 'pooling_mode_cls_token': cls,
            'pooling_mode_mean_tokens': not cls, 'pooling_mode_max_tokens': False,
            'pooling_mode_mean_sqrt_len_tokens': False}
    if (modules != expected or pooling != pool or not isinstance(sequence, dict)
            or sequence.get('max_seq_length') != (512 if cls else 256)
            or sequence.get('do_lower_case') is not cls):
        raise Fault('NEEDS_ADAPTER', 'Sentence-transformer modules, pooling or sequence settings differ from the reviewed encoder')


def check_weights(kind, sha256):
    if sha256 != WEIGHTS[kind]:
        raise Fault('NEEDS_ADAPTER', 'Encoder weights differ from the reviewed text embedding checkpoint')

"""Reviewed multilingual Whisper variants and pinned base/small source assets."""
import hashlib
import json

from ..protocol import Fault

# Order is mel filters, encoder layers, decoder layers, width, heads, vocabulary.
DIMENSIONS = {'whisper': (128,32,4,1280,20,51866), 'whisper-base': (80,6,6,512,8,51865),
              'whisper-small': (80,12,12,768,12,51865)}
FIELDS = ('num_mel_bins','encoder_layers','decoder_layers','d_model','decoder_attention_heads','vocab_size')
FILES = ('added_tokens.json','config.json','generation_config.json','merges.txt','normalizer.json',
         'preprocessor_config.json','special_tokens_map.json','tokenizer.json','tokenizer_config.json','vocab.json')
# Native source and canonical {filename: sha256} processor manifest at the catalog pins.
PINNED = {
    'whisper-base': ('07cadb9f25677c8d50df603e66a98fbd842cce45047139baeb16e6219a1e807b',
                     '9af41e946d783da7da6497bbda8ad6b0fc1852690a5779aa32b0f526ed4edfbd'),
    'whisper-small': ('1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b',
                      'f5464539683322098437fceb66c600759e284e5140b7bc2a3ea6a048e661de73'),
}


CT2 = 'faster-whisper-small'
CT2_ID = CT2 + '.v1'
IDS = ('whisper.v1', CT2_ID)
CT2_CONFIG = '824a7410b7fcc8568b29d4aefcde0279994ad3f1ffb59a9cc93b7495e48fd0e9'
CT2_FILES = ('config.json','tokenizer.json','vocabulary.txt')
CT2_WEIGHT = '3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671'
PINNED[CT2] = (CT2_WEIGHT, '363aed4c3e8da56a47051a819ee622809598f816ac530d1791e8e6bc8160fcb5')
KINDS = (*DIMENSIONS, CT2)


def processor_files(kind):
    return CT2_FILES if kind == CT2 else FILES


def weight_file(kind):
    return 'model.bin' if kind == CT2 else 'model.safetensors'


def kind_for(config):
    if 'lang_ids' in config and 'model_type' not in config:
        fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(',',':')).encode()).hexdigest()
        if fingerprint == CT2_CONFIG:
            return CT2
    shape = tuple(config.get(k) for k in FIELDS)
    if (config.get('model_type') == 'whisper' and config.get('architectures') == ['WhisperForConditionalGeneration']
            and 'auto_map' not in config
            and config.get('max_source_positions') == 1500 and config.get('max_target_positions') == 448):
        for kind, expected in DIMENSIONS.items():
            if shape == expected:
                return kind
    raise Fault('NEEDS_ADAPTER', 'No reviewed multilingual Whisper configuration matches this source')


def check_files(kind, hashes):
    weight, processor = PINNED[kind]
    if hashes.get(weight_file(kind)) != weight:
        raise Fault('NEEDS_ADAPTER', 'Whisper checkpoint differs from the reviewed weights')
    manifest = {name: hashes.get(name) for name in processor_files(kind)}
    fingerprint = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if fingerprint != processor:
        raise Fault('NEEDS_ADAPTER', 'Whisper processor differs from the reviewed checkpoint')

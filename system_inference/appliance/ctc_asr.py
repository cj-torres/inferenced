"""Pinned acoustic-only wav2vec2 CTC checkpoints and their speech input contract."""
from ..protocol import Fault


PROFILES = {'wav2vec2-ctc-ja': {'repository': 'jonatasgrosman/wav2vec2-large-xlsr-53-japanese',
                     'language': 'ja',
                     'assets': {'config.json': '552b8c8c85c54a761899eb94b5eb3d58166e769df8e26cf515ab9da695772cd7',
                                'preprocessor_config.json': 'c403ce09975b90dff0dd8302c42d422e9de1f166cd7772df23490069893cb0cf',
                                'pytorch_model.bin': '4f6821dcd79770fcd4c11487c4ee5c040b3a7e1863425224014ba5ea8fbc1b67',
                                'special_tokens_map.json': 'bb7068de1150661a10b55f9e4b12a0e77af8bf91f5e45e1b58afaf1d0e17f675',
                                'vocab.json': '9ffedf9c2da2617b01c4227a4db875d2dfd4e8c31fb9a13182d03c3280679ffe'}},
 'wav2vec2-ctc-pt': {'repository': 'jonatasgrosman/wav2vec2-large-xlsr-53-portuguese',
                     'language': 'pt',
                     'assets': {'config.json': 'ea1d581f043b854671b11d6b7db606e1ec5aafbfdd6b964c3f2f5975e335761c',
                                'preprocessor_config.json': 'ca5999a45e98bb76ea87a461ba28a23ad32a5bb9f733b8e0f6546ff38b6c612d',
                                'pytorch_model.bin': 'c244caf8395a0c333bdc877e7b62ce5efea12ad8cfec0851c0fe6efb844b834e',
                                'special_tokens_map.json': 'bb7068de1150661a10b55f9e4b12a0e77af8bf91f5e45e1b58afaf1d0e17f675',
                                'vocab.json': '66b0813833e1536fb028f675e10ceda8254e6ee400d8cfd48359f39982190696'}}}
IDS = tuple(kind + '.v1' for kind in PROFILES)
PROCESSOR_FILES = ('config.json', 'preprocessor_config.json', 'special_tokens_map.json', 'vocab.json')


def match(config, config_hash):
    for kind, profile in PROFILES.items():
        if config.get('architectures') == ['Wav2Vec2ForCTC'] and config_hash == profile['assets']['config.json']:
            return kind
    raise Fault('NEEDS_ADAPTER', 'Unknown Wav2Vec2 CTC checkpoint configuration')


def check_files(kind, assets):
    if assets != PROFILES[kind]['assets']:
        raise Fault('NEEDS_ADAPTER', 'The CTC acoustic checkpoint, processor or vocabulary differs from the reviewed source')


def specifications():
    return {kind: {
        'source': profile['repository'], 'export': None, 'recipe': kind + '.v1',
        'settings': {'language': profile['language'], 'decoding': 'greedy_ctc', 'sample_rate': 16000,
                     'minimum_samples': 400, 'max_clip_seconds': 10},
        'networks': {'model': 'onnx/model.onnx'}, 'tasks': ['transcription'], 'targets': ['cpu'],
        'memory_bytes': 5 * 1024**3, 'preparation_memory_bytes': 10 * 1024**3, 'device_memory_bytes': 0,
    } for kind, profile in PROFILES.items()}

"""Reviewed CPU short-clip CLAP audio/text scoring contract."""
from ..protocol import Fault

KIND = "clap-htsat-fused"
ID = KIND + ".v1"
ASSETS = {'config.json': 'b1d63489dc5061da229c23d2b11e9ca731639574449f82319fabb01da7fcf480',
 'model.safetensors': '3f648de6d030e17494be455d323b8d191233fbae0c7ce0ba745fd21a926a63a6',
 'preprocessor_config.json': '072bdd9ba771b6d213c56f15c0f765e33192b92e481581b52271cf16c9013684',
 'special_tokens_map.json': '06e405a36dfe4b9604f484f6a1e619af1a7f7d09e34a8555eb0b77b66318067f',
 'tokenizer.json': '77ef92283d67f0d97e1454909a964afcbfa2019f0fb9f18f8e88d5c25c3ba729',
 'tokenizer_config.json': '377f91458f7729a4574a84c77bdce67dbc3c58c1a345a29bbf8c4eb1307948a3'}
PROCESSOR_FILES = tuple(p for p in ASSETS if p != 'model.safetensors')
NETWORKS = {tower: f'onnx/{tower}/model.onnx' for tower in ('audio','text')}
EXPORT_FILES = {'onnx/mel.npy', *NETWORKS.values(), 'onnx/audio/weights.bin', 'onnx/text/weights.bin'}
SPEC = {
    'source': 'laion/clap-htsat-fused', 'recipe': ID, 'export': None, 'tasks': ['scoring'],
    'settings': {'sampling_rate': 48000, 'max_clip_seconds': 10, 'max_label_tokens': 77,
                 'audio_preprocessing': 'single-clip fusion, repeatpad', 'score': 'logits_per_audio'},
    'networks': NETWORKS, 'targets': ['cpu'], 'memory_bytes': 4*1024**3,
    'preparation_memory_bytes': 8*1024**3, 'device_memory_bytes': 0,
}


def check_files(assets):
    if assets != ASSETS:
        raise Fault('NEEDS_ADAPTER', 'CLAP weights, audio processor or tokenizer differ from the reviewed checkpoint')

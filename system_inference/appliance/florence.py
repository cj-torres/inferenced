"""Pinned original Florence-2-base image captioning contract."""
from ..protocol import Fault

KIND = "florence2-base-caption"
ID = KIND + ".v1"
ASSETS = {
    "config.json": "c666d0fe0172d46e115e8fba6cd93cd83714575b33a73005cab8d24ce2a3aa8f",
    "preprocessor_config.json": "2f5921bbc53c7cc04251e1027b45b1cec726276be6db23d1bb40641bfbe2cf29",
    "tokenizer.json": "847bbeab6174d66a88898f729d52fa8d355fafe1bea101cf960dd404581df70e",
    "tokenizer_config.json": "79ffcf43af8ebda99d165f61d243180da2e2639952e41e71e11611c18770489c",
    "model.safetensors": "03075d2d2d2bbd3e180b9ba0afae4aa8563226e2d32911656966e05b2f2ee060"
}
PROCESSOR_FILES = tuple(key for key in ASSETS if key != 'model.safetensors')
NETWORKS = {tower: f'onnx/{tower}/model.onnx' for tower in ('encoder','decoder')}
EXPORT_FILES = {*NETWORKS.values(), 'onnx/encoder/weights.bin', 'onnx/decoder/weights.bin'}
SPEC = {
    'source':'microsoft/Florence-2-base', 'recipe':ID, 'export':None, 'tasks':['generation'],
    'settings':{'caption_task':'<CAPTION>', 'prompt':'What does the image describe?', 'image_size':768,
                'max_output_tokens':48, 'decoding':'greedy', 'no_repeat_ngram_size':3},
    'networks':NETWORKS, 'targets':['cpu'], 'memory_bytes':5*1024**3,
    'preparation_memory_bytes':9*1024**3, 'device_memory_bytes':0,
}


def check_files(assets):
    if assets != ASSETS:
        raise Fault('NEEDS_ADAPTER', 'Florence weights, tokenizer or image processor differ from the reviewed checkpoint')

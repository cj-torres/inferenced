"""Reviewed CPU vision checkpoint, tokenizer and image processor identities."""
import hashlib
import json
from ..protocol import Fault

FILES = ('config.json','merges.txt','preprocessor_config.json','special_tokens_map.json',
         'tokenizer.json','tokenizer_config.json','vocab.json')
PROFILES = {'clip-base-p32': {'repository': 'openai/clip-vit-base-patch32',
                   'config': '8ac173b4dba19f0f1897a60149f41a1e86315086ed8b9cbbaf5b1bdd7e2d013f',
                   'weight': 'pytorch_model.bin',
                   'sha256': 'a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f',
                   'dimension': 512,
                   'processor': '2b9c196f91af6f40a89a0fd5e9d661f567b913081aefdbce71fd49373602e11b'},
 'clip-large-p14': {'repository': 'openai/clip-vit-large-patch14',
                    'config': '372298cd8b9cf79528f3c4d4a07d8d52aa90e7d855603d5836f6a7ca07bcd23c',
                    'weight': 'model.safetensors',
                    'sha256': 'a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb',
                    'dimension': 768,
                    'processor': '8fea600bb808cdab89e4834fb8e846fef56c1d4b6d99cf0e33273779b8d54d75'},
 'clip-laion-b32': {'repository': 'laion/CLIP-ViT-B-32-laion2B-s34B-b79K',
                    'config': 'ca30354d85915b510f694ee1d9e9556a0ea4253acc94b96fcd18de101ecc8476',
                    'weight': 'model.safetensors',
                    'sha256': '74813fbcdc750f235c9784c367ca1394d2a5c25eb0aac92761752ac239db7cff',
                    'dimension': 512,
                    'processor': 'fdbddae866c3e151788ade6d765a320a54f5212a51085737efff1034b4e0fc15'}}
CLIP_KINDS = tuple(PROFILES)
IDS = tuple(kind + '.v1' for kind in CLIP_KINDS)
IMAGE_FILES = ('config.json','preprocessor_config.json')
IMAGE_PROFILES = {'vit-imagenet': {'repository': 'google/vit-base-patch16-224',
                  'config': '78b1c86c930185632e106af9fe983a28f0a7114b704290c114b2825c42ed5adf',
                  'weight': 'model.safetensors',
                  'sha256': '1cea07110a4a47edc51420b2dda6f3b8b58e7256e8f44b4ea6aa9696162ccb5d',
                  'dimension': 768,
                  'processor': 'cad7f7594fe740b987e7cb0bf0f9c22e7d0aa39b435d0b63a96a92a08eca76ed'},
 'dinov2-base': {'repository': 'facebook/dinov2-base',
                 'config': 'faf37ffaf36374cc1a7d6a55c5627c9a03d193d6a019b0acd412f1940dffabcf',
                 'weight': 'model.safetensors',
                 'sha256': 'd73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841',
                 'dimension': 768,
                 'processor': '7bb962496d926814ea92eacfc1b50494a164876bcc903a254ca8c07c6754b206'}}
IMAGE_IDS = tuple(kind + '.v1' for kind in IMAGE_PROFILES)
PROFILES.update(IMAGE_PROFILES)


def processor_files(kind):
    return IMAGE_FILES if kind in IMAGE_PROFILES else FILES


def imagenet_labels(config):
    return [config['id2label'][str(i)] for i in range(1000)]


def class_index(labels, candidate):
    if candidate.isascii() and candidate.isdecimal() and len(candidate) <= 3:
        index = int(candidate)
        if str(index) == candidate and index < len(labels):
            return index
    matches = [i for i, label in enumerate(labels) if label == candidate]
    if len(matches) == 1:
        return matches[0]
    raise Fault('UNSUPPORTED_OPTION', 'Use a unique published ImageNet class label or its numeric ID from 0 to 999')



def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def match(config):
    fingerprint = digest(config)
    for kind, row in PROFILES.items():
        if row['config'] == fingerprint:
            return kind
    raise Fault('NEEDS_ADAPTER', 'No reviewed vision checkpoint matches this configuration')


def check(kind, hashes):
    spec = PROFILES[kind]
    if hashes.get(spec['weight']) != spec['sha256'] or digest({p:hashes.get(p) for p in processor_files(kind)}) != spec['processor']:
        raise Fault('NEEDS_ADAPTER', 'Vision model weights or processor differ from the reviewed checkpoint')

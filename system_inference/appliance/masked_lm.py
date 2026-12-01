"""Exact native checkpoint and tokenizer contracts for masked token scoring."""
from typing import NamedTuple

from ..protocol import Fault

PROCESSOR_FILES = ('config.json', 'tokenizer.json', 'tokenizer_config.json')
FILES = (*PROCESSOR_FILES, 'model.safetensors')


class Checkpoint(NamedTuple):
    repository: str
    architecture: str
    vocab_size: int
    assets: dict


GENERATOR = 'mdeberta-v3-base-generator-mask'
GENERATOR_WEIGHT = 'pytorch_model.generator.bin'
CHECKPOINTS = {
    'bert-base-uncased-mask': Checkpoint('google-bert/bert-base-uncased', 'BertForMaskedLM', 30522, {
        'config.json': '7160e1553ad2ca51d8c1cb066be533db31826e12d173824c1bb0cb1a4f187d20',
        'tokenizer.json': 'ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98',
        'tokenizer_config.json': 'a025160ef0431f1a392f6f050c1310f4c5d9fb6f275932dbccba73c4d214bf10',
        'model.safetensors': '68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3',
    }),
    'xlm-roberta-base-mask': Checkpoint('FacebookAI/xlm-roberta-base', 'XLMRobertaForMaskedLM', 250002, {
        'config.json': 'd66ed8cd4f2a93b358c245e50736fa389ed4f35c0bae7aad0b32abb20c62b579',
        'tokenizer.json': 'a898ea75433890f6610f4e470b8ebeb0c21dce5c8dd61f892eb09eb5919d2e2c',
        'tokenizer_config.json': '994f46754c5bf4014f1aa92d34b1374319c3a6b3f702105cd5b742beaecd18ce',
        'model.safetensors': '6fd4797bc397c3b8b55d6bb5740366b57e6a3ce91c04c77f22aafc0c128e6feb',
    }),
    'roberta-base-mask': Checkpoint('FacebookAI/roberta-base', 'RobertaForMaskedLM', 50265, {
        'config.json': 'ef0185e2aae6e06c5f105a285006952c340e20c7dbf43c86ec82601b13fc45e9',
        'tokenizer.json': '847bbeab6174d66a88898f729d52fa8d355fafe1bea101cf960dd404581df70e',
        'tokenizer_config.json': '994f46754c5bf4014f1aa92d34b1374319c3a6b3f702105cd5b742beaecd18ce',
        'model.safetensors': '5bde1d28afb363d0103324efeb5afc8b2b397fe5e04beabb9b1ef355255ade81',
    }),
    'distilbert-base-uncased-mask': Checkpoint('distilbert/distilbert-base-uncased', 'DistilBertForMaskedLM', 30522, {
        'config.json': '69c94b0222d5d1f4b0ad027ca7416cdafb98378cbbb8305d0bf47c9365c60c83',
        'tokenizer.json': 'ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98',
        'tokenizer_config.json': 'a025160ef0431f1a392f6f050c1310f4c5d9fb6f275932dbccba73c4d214bf10',
        'model.safetensors': '5e3f1108e3cb34ee048634875d8482665b65ac713291a7e32396fb18f6ff0063',
    }),
    'roberta-large-mask': Checkpoint('FacebookAI/roberta-large', 'RobertaForMaskedLM', 50265, {
        'config.json': '82ba49810e6441735e696033ac2512ee09da555507b2917ac3865b202d592cc3',
        'tokenizer.json': '847bbeab6174d66a88898f729d52fa8d355fafe1bea101cf960dd404581df70e',
        'tokenizer_config.json': '994f46754c5bf4014f1aa92d34b1374319c3a6b3f702105cd5b742beaecd18ce',
        'model.safetensors': '047c85f0b96269cd62e6f732644f067004eebd95af5b5d35965ae2528f13bf38',
    }),
    'xlm-roberta-large-mask': Checkpoint('FacebookAI/xlm-roberta-large', 'XLMRobertaForMaskedLM', 250002, {
        'config.json': 'ec7c3a99c58a38ebb702a2297f1c4586944e841b5eb29d201ff87e0f9c9abe0e',
        'tokenizer.json': 'a898ea75433890f6610f4e470b8ebeb0c21dce5c8dd61f892eb09eb5919d2e2c',
        'tokenizer_config.json': '994f46754c5bf4014f1aa92d34b1374319c3a6b3f702105cd5b742beaecd18ce',
        'model.safetensors': '2dfa19f172412917cab174da04b46e2134811b723666965fd0aabd97caa6e23b',
    }),
    'mdeberta-v3-base-generator-mask': Checkpoint('microsoft/mdeberta-v3-base', 'DebertaV2Generator', 251000, {
        'config.json': 'bcffcd343dc5efa5ef2d5a58d2b405eed108f01cc45b48d0a907b333ec41801f',
        'tokenizer_config.json': '3f3978e0c036f2c2588cac34a6047cbb0af0b0dc1814254e291028529805496d',
        'generator_config.json': '07847ec0ce8f311d803521afba4c9a66c221a081ce1c57a364fa4eda8deed592',
        'spm.model': '13c8d666d62a7bc4ac8f040aab68e942c861f93303156cc28f5c7e885d86d6e3',
        'pytorch_model.generator.bin': '6ed99a7559e70706a5d8cd4fec61563e8d2681316ef02408ead469b6f0107006',
    }),
}
IDS = tuple(kind + '.v1' for kind in CHECKPOINTS)
ARCHITECTURES = tuple([c.architecture] for c in CHECKPOINTS.values())


def processor_files(kind):
    return tuple(p for p in CHECKPOINTS[kind].assets if p != weight_file(kind))


def weight_file(kind):
    return GENERATOR_WEIGHT if kind == GENERATOR else 'model.safetensors'


def match(config, config_sha):
    for kind, checkpoint in CHECKPOINTS.items():
        architecture = (config.get('model_type') == 'deberta-v2' if kind == GENERATOR
                        else config.get('architectures') == [checkpoint.architecture])
        if architecture and config_sha == checkpoint.assets['config.json']:
            return kind
    raise Fault('NEEDS_ADAPTER', 'Unknown masked language checkpoint configuration')


def check_files(kind, assets):
    if assets != CHECKPOINTS[kind].assets:
        raise Fault('NEEDS_ADAPTER', 'Masked language weights or tokenizer differ from the reviewed checkpoint')


def specifications():
    result = {}
    for kind, checkpoint in CHECKPOINTS.items():
        bert = checkpoint.architecture in ('BertForMaskedLM', 'DistilBertForMaskedLM', 'DebertaV2Generator')
        result[kind] = {
            'source': checkpoint.repository, 'export': None, 'recipe': kind + '.v1', 'tasks': ['scoring'],
            'settings': {'mask': '[MASK]' if bert else '<mask>', 'max_input_tokens': 128,
                         'vocabulary_size': checkpoint.vocab_size, 'pad_id': 0 if bert else 1},
            'networks': {'model': 'onnx/model.onnx'}, 'targets': ['cpu'],
            'memory_bytes': 6 * 1024**3, 'device_memory_bytes': 0, 'preparation_memory_bytes': 12 * 1024**3,
        }
    return result

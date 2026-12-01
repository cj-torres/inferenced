"""Reviewable source identities and public CPU generation contracts."""
from typing import NamedTuple
from ..protocol import Fault

CONTEXT = 128


class Profile(NamedTuple):
    repository: str
    architecture: str
    eos_ids: tuple
    assets: dict


T5 = 't5-small-greedy'
T5_ID = T5 + '.v1'


PROFILES = {
    T5: Profile('google-t5/t5-small', 'T5ForConditionalGeneration', (1,), {
        'config.json': '530e25060e3a8d5f7b0fcf53bfea9f3601165161f3b1914676e98d97cf07bcf1',
        'generation_config.json': 'f5a1c7e2be8092018d8835128987edf0111637dd98e90599cc80310fef75d95a',
        'spiece.model': 'd60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86',
        'tokenizer.json': 'd2acde0d8d71dd30a711834b07781b9c89feaac33fd332f60507699282740066',
        'tokenizer_config.json': 'd1e7146101aa96282057f374aa9c3b260fba2109e5990edb1775d6efc70ffa3c',
        'model.safetensors': 'bd944e5f1b3ad9b70dd9d00010a517059e19265671076b8b0a4a58d9491842bc',
        'onnx/encoder_model.onnx': '3ebb633a3a8121ca86badcd8fa84eae8a32ce49a938af351731d430f136e0dc4',
        'onnx/decoder_model.onnx': '2256c6365e8243581be4d67b4cd19b9c483de8e998bf319194f4a709d0efa9a4',
    }),
    'qwen2.5-1.5b-greedy': Profile('Qwen/Qwen2.5-1.5B-Instruct', 'Qwen2ForCausalLM', (151645, 151643), {
        'config.json': '98d2ff8cc47488d08a2b0b3acf4eb99ef210779b42bd48605f6b8e36acdbf670',
        'generation_config.json': 'e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6',
        'model.safetensors': 'dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee',
        'tokenizer.json': 'c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539',
        'tokenizer_config.json': '5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583',
    }),
    'gpt2-greedy': Profile('openai-community/gpt2', 'GPT2LMHeadModel', (50256,), {
        'config.json': '0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4',
        'generation_config.json': 'ed0b32ac72c0f5f44a719abb2d7786ea5146c871f83717b7f2018065954de02b',
        'model.safetensors': '248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707',
        'onnx/decoder_model.onnx': 'e3fc9615868ff8f5e0429b892a0f6ca692784ba6c4ca31c4e9ee8218e7cce34f',
        'tokenizer.json': '8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6',
        'tokenizer_config.json': '5e04eb606e3a1583530a42e36c2a6b6615c86f34fe77e44d9ddeb43ff940931f',
    }),
    'opt-125m-greedy': Profile('facebook/opt-125m', 'OPTForCausalLM', (2,), {
        'config.json': '54162c9cd0377110df1859dfabebb106fc0988c8aadb88207ce1ee0d34985df6',
        'generation_config.json': 'd37de99f9835d7a4d0916257f724504d12c4a668f36a50b2d42e09ba4ebd05d5',
        'merges.txt': '1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5',
        'pytorch_model.bin': '2d74da6615135c58cf3cf9ad4cb11e7c613ff9e55fe658a47ab83b6c8d1174a9',
        'special_tokens_map.json': '0f3cd5f307a2735cfee31ddf33be88655e8be165ee2cdc26ced966f04258adf0',
        'tokenizer_config.json': 'd1e4185b43a0a06421ab7218d5c1a775350bd13024507b34fbed25dcf6c14c6b',
        'vocab.json': '06b4d46c8e752d410213d9548eb27a54db70fda0319b6271fb8d59dead5e1cab',
    }),
    'qwen3-0.6b-greedy': Profile('Qwen/Qwen3-0.6B', 'Qwen3ForCausalLM', (151645, 151643), {
        'config.json': '660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd',
        'generation_config.json': '2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2',
        'model.safetensors': 'f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b',
        'tokenizer.json': 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4',
        'tokenizer_config.json': 'd5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101',
    }),
}
IDS = tuple(kind + '.v1' for kind in PROFILES)
ARCHITECTURES = tuple([p.architecture] for p in PROFILES.values())


def match(config, config_sha):
    for kind, profile in PROFILES.items():
        if config.get('architectures') == [profile.architecture] and profile.assets['config.json'] == config_sha:
            return kind
    raise Fault('NEEDS_ADAPTER','No reviewed causal language checkpoint matches the configuration')


def check_files(kind, files):
    if files != PROFILES[kind].assets:
        raise Fault('NEEDS_ADAPTER','Causal language weights, graph or tokenizer differ from the reviewed source')


def is_network(path):
    return path.endswith(('.safetensors', '.bin', '.onnx'))


def specifications():
    result = {}
    for kind, profile in PROFILES.items():
        prompt_format = {'Qwen2ForCausalLM':'qwen2.5-single-user', 'Qwen3ForCausalLM':'qwen3-single-user-nonthinking'}.get(profile.architecture, 'literal')
        serving, preparation = {'Qwen2ForCausalLM':(13, 16), 'Qwen3ForCausalLM':(7, 12)}.get(profile.architecture, (3, 6))
        result[kind] = {
            'source': profile.repository, 'export': None, 'recipe': kind + '.v1', 'tasks': ['generation'],
            'settings': {'max_input_tokens': CONTEXT, 'max_output_tokens': CONTEXT, 'decoding': 'greedy',
                         'context_tokens': CONTEXT, 'eos_token_ids': list(profile.eos_ids),
                         'prompt_format': prompt_format,
                         **({'repetition_penalty':1.1} if kind == 'qwen2.5-1.5b-greedy' else {})},
            'networks': {'model': 'onnx/model.onnx'}, 'targets': ['cpu'],
            'memory_bytes': serving * 1024**3, 'device_memory_bytes': 0,
            'preparation_memory_bytes': preparation * 1024**3,
        }
    result[T5]['settings'] = {'max_input_tokens':512, 'max_output_tokens':128, 'decoding':'greedy',
                              'prompt_format':'literal', 'decoder_start_token_id':0, 'eos_token_ids':[1]}
    result[T5]['networks'] = {'encoder':'onnx/encoder_model.onnx','decoder':'onnx/decoder_model.onnx'}
    return result

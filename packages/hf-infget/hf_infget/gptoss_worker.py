"""Prepare and verify the published GPT-OSS-20B CPU INT4 GenAI decoder."""
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

QUESTIONS = (
    'Answer with one word. What is the capital of France?',
    'Answer with only the integer. What is 7 times 8?',
)


def standardize(source, output):
    import onnx

    graph = onnx.load(source, load_external_data=False)
    default, = [op for op in graph.opset_import if not op.domain]
    legacy, = [node for node in graph.graph.node if not node.domain and node.op_type == 'SimplifiedLayerNormalization']
    if default.version != 21 or len(legacy.input) != 2 or len(legacy.output) != 1:
        raise RuntimeError('Unexpected GPT-OSS normalization node')
    legacy.op_type = 'RMSNormalization'
    default.version = 23
    onnx.save(graph, output)


def reference(source, fixtures):
    import torch
    from safetensors import safe_open
    from transformers import GptOssConfig, GptOssForCausalLM
    from transformers.integrations.mxfp4 import convert_moe_packed_tensors
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssRotaryEmbedding

    class ExpertProjection:
        # Transformers' eager expert forward indexes these weights one expert at a time.
        def __init__(self, blocks, scales):
            self.blocks = blocks
            self.scales = scales

        def __getitem__(self, index):
            selected = slice(int(index), int(index) + 1)
            return convert_moe_packed_tensors(self.blocks[selected], self.scales[selected], dtype=torch.float32, rows_per_chunk=65536)[0]

    torch.set_num_threads(3)
    config = GptOssConfig.from_pretrained(source, local_files_only=True)
    config._attn_implementation = 'eager'
    config._experts_implementation = 'eager'
    with torch.device('meta'):
        model = GptOssForCausalLM(config)
    index = json.loads((source / 'model.safetensors.index.json').read_text())['weight_map']
    shards = {name: safe_open(source / name, framework='pt', device='cpu') for name in set(index.values())}
    dense_weights = {name: shards[shard].get_tensor(name).to(torch.float32) for name, shard in index.items()
                     if not name.endswith(('_blocks', '_scales'))}
    loaded = model.load_state_dict(dense_weights, strict=False, assign=True)
    missing = set(loaded.missing_keys)
    accessed = set(dense_weights)
    for i, layer in enumerate(model.model.layers):
        for projection in ('gate_up_proj', 'down_proj'):
            prefix = f'model.layers.{i}.mlp.experts.{projection}'
            missing.remove(prefix)
            blocks, scales = prefix + '_blocks', prefix + '_scales'
            weights = ExpertProjection(shards[index[blocks]].get_slice(blocks), shards[index[scales]].get_slice(scales))
            delattr(layer.mlp.experts, projection)
            setattr(layer.mlp.experts, projection, weights)
            accessed.update((blocks, scales))
    model.model.rotary_emb = GptOssRotaryEmbedding(config)
    if missing or loaded.unexpected_keys or accessed != set(index) or any(t.is_meta for t in model.parameters()):
        raise ValueError('Ranked model did not load every source tensor')
    model.eval()
    sequences = [row['input_ids'] + row['generated_ids'] for row in fixtures]
    width = max(map(len, sequences))
    batch = torch.full((len(sequences), width), config.pad_token_id, dtype=torch.int64)
    attention = torch.zeros_like(batch)
    for i, ids in enumerate(sequences):
        batch[i, :len(ids)] = torch.tensor(ids)
        attention[i, :len(ids)] = 1
    with torch.inference_mode():
        logits = model(input_ids=batch, attention_mask=attention, use_cache=False).logits
    for i, case in enumerate(fixtures):
        first = len(case['input_ids']) - 1
        last = len(sequences[i])
        predicted = logits[i, first:last].argmax(-1).tolist()
        case['native_greedy_ids_on_prefix'] = predicted[:-1]
        case['native_following_token'] = predicted[-1]
    return {'ranked_checkpoint_tensors': len(accessed), 'reference_precision': 'FP32 on original BF16 and MXFP4 source weights', 'fixtures': fixtures}


def generate(source, directory):
    import onnxruntime_genai as og
    from transformers import AutoTokenizer

    original = AutoTokenizer.from_pretrained(source, local_files_only=True)
    model = og.Model(str(directory))
    tokenizer = og.Tokenizer(model)
    fixtures = []
    for question in QUESTIONS:
        rendered = original.apply_chat_template([{'role': 'user', 'content': question}], add_generation_prompt=True,
                                                tokenize=False, reasoning_effort='low')
        rendered += '<|channel|>final<|message|>'
        ids = [int(token) for token in tokenizer.encode(rendered)]
        if ids != original.encode(rendered, add_special_tokens=False):
            raise ValueError('Tokenizer disagrees with the original Harmony prompt IDs')
        params = og.GeneratorParams(model)
        params.set_search_options(do_sample=False, max_length=len(ids) + 8)
        generator = og.Generator(model, params)
        generator.append_tokens(ids)
        while not generator.is_done():
            generator.generate_next_token()
        generated = generator.get_sequence(0)[len(ids):].tolist()
        fixtures.append({'question': question, 'input_ids': ids, 'generated_ids': generated,
                         'generated_text': original.decode(generated, skip_special_tokens=True)})
        del generator
    return fixtures


def build(source, output):
    converted = source / 'converted'
    for filename in ('chat_template.jinja', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json'):
        shutil.copyfile(source / filename, output / filename)
    shutil.copyfile(converted / 'model.onnx.data', output / 'model.onnx.data')
    standardize(converted / 'model.onnx', output / 'model.onnx')
    config = json.loads((converted / 'genai_config.json').read_text())
    settings = config['model']['decoder']['session_options']
    settings.update(intra_op_num_threads=3, inter_op_num_threads=1)
    (output / 'genai_config.json').write_text(json.dumps(config, indent=2) + '\n')
    with tempfile.TemporaryDirectory() as folder:
        report = Path(folder) / 'fixtures.json'
        for phase in ('generate', 'reference'):
            subprocess.run([sys.executable, '-I', '-B', __file__, phase, str(source), str(output), str(report)], check=True)
        result = json.loads(report.read_text())
    stop_ids = set(config['model']['eos_token_id'])
    for row in result['fixtures']:
        if (not row['generated_ids'] or len(row['generated_ids']) == 8 or
                row['native_greedy_ids_on_prefix'] != row['generated_ids'] or row['native_following_token'] not in stop_ids):
            raise ValueError('Quantized and native predictions diverged on a closed-answer qualification prompt')
    return {**result, 'scope': 'CPU greedy Harmony final-channel completion on two closed prompts',
            'versions': {k: version(k) for k in ('torch', 'transformers', 'onnxruntime-genai', 'onnxruntime')}}


if __name__ == '__main__':
    phase, source, output, report = sys.argv[1:]
    path = Path(report)
    if phase == 'generate':
        data = generate(Path(source), Path(output))
    elif phase == 'reference':
        data = reference(Path(source), json.loads(path.read_text()))
    else:
        raise ValueError('Unknown GPT-OSS build phase')
    path.write_text(json.dumps(data))

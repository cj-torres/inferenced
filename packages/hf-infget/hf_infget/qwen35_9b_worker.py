"""Assemble Qwen3.5-9B's CPU text decoder and compare with the ranked text model."""
import argparse
import json
from importlib.metadata import version
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

PROMPTS = ('Answer with one word. What is the capital of France?', 'Answer with only the integer. What is 7 times 8?')


def render(prompt):
    return '<|im_start|>user\n' + prompt + '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'


def prepare(source, output):
    import numpy as np
    import onnx
    import torch
    from onnx import TensorProto, helper
    from safetensors import safe_open

    index = json.loads((source / 'model.safetensors.index.json').read_text())['weight_map']
    converted = source / 'converted'
    model = onnx.load(converted / 'model.onnx', load_external_data=False)
    graph = model.graph
    tensors = {t.name: t for t in graph.initializer}
    # The upstream export takes embeddings and uses Qwen's fused (1 + weight) RMS scales.
    compared = []
    with (converted / 'model.onnx.data').open('rb') as data:
        for layer in (0, 15, 31):
            for kind in ('input_layernorm', 'post_attention_layernorm'):
                ranked_name = f'model.language_model.layers.{layer}.{kind}.weight'
                with safe_open(source / index[ranked_name], framework='pt') as shard:
                    ranked = (shard.get_tensor(ranked_name) + 1).float().numpy()
                tensor = tensors[f'model.layers.{layer}.{kind}.weight']
                fields = {entry.key: entry.value for entry in tensor.external_data}
                if fields['location'] != 'model.onnx.data' or tensor.data_type != TensorProto.FLOAT or list(tensor.dims) != [4096]:
                    raise ValueError('Unexpected external normalization tensor')
                data.seek(int(fields['offset']))
                imported = np.frombuffer(data.read(int(fields['length'])), dtype='<f4')
                if not np.array_equal(imported, ranked):
                    raise ValueError('Source normalization differs for ' + ranked_name)
                compared.append(ranked_name)

    name = 'model.language_model.embed_tokens.weight'
    sidecar = 'embedding.fp16'
    with safe_open(source / index[name], framework='pt') as shard, (output / sidecar).open('xb') as stream:
        weights = shard.get_slice(name)
        shape = weights.get_shape()
        if list(shape) != [248320, 4096]:
            raise ValueError('Unexpected rank-59 token embedding shape')
        for start in range(0, shape[0], 512):
            weights[start:start + 512].to(torch.float16).numpy().tofile(stream)
    embedding = TensorProto(name='ranked_word_embeddings', data_type=TensorProto.FLOAT16, dims=shape,
                            data_location=TensorProto.EXTERNAL)
    embedding.external_data.add(key='location', value=sidecar)
    embedding.external_data.add(key='length', value=str((output / sidecar).stat().st_size))
    graph.initializer.append(embedding)
    original_input, = [value for value in graph.input if value.name == 'inputs_embeds']
    graph.input.remove(original_input)
    graph.input.insert(0, helper.make_tensor_value_info('input_ids', TensorProto.INT64, ['batch_size', 'sequence_length']))
    graph.node.insert(0, helper.make_node('Gather', ['ranked_word_embeddings', 'input_ids'], ['inputs_embeds'], axis=0))
    standard, = [op for op in model.opset_import if not op.domain]
    legacy = [n for n in graph.node if not n.domain and n.op_type == 'SimplifiedLayerNormalization']
    if standard.version != 21 or len(legacy) != 41 or any(len(n.input) != 2 or len(n.output) != 1 for n in legacy):
        raise ValueError('Unexpected normalization operators in Qwen3.5-9B')
    for node in legacy:
        node.op_type = 'RMSNormalization'
    standard.version = 23
    shutil.copyfile(converted / 'model.onnx.data', output / 'model.onnx.data')
    onnx.save(model, output / 'model.onnx')
    for name in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja'):
        shutil.copyfile(source / name, output / name)
    shutil.copyfile(__file__, output / 'generate.py')
    return compared


class Decoder:
    def __init__(self, root):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        options.inter_op_num_threads = 1
        self.model = ort.InferenceSession(str(root / 'model.onnx'), options, providers=['CPUExecutionProvider'])
        self.tokenizer = Tokenizer.from_file(str(root / 'tokenizer.json'))
        self.stop = {self.tokenizer.token_to_id(s) for s in ('<|im_end|>', '<|endoftext|>')}
        self.shapes = {p.name: tuple(d if isinstance(d,int) else {'batch_size':1, 'past_sequence_length':0}[d] for d in p.shape)
                       for p in self.model.get_inputs() if p.name.startswith('past_key_values.')}
        self.names = [v.name.replace('present.', 'past_key_values.') for v in self.model.get_outputs()[1:]]
        if len(self.shapes) != 64 or set(self.names) != set(self.shapes):
            raise ValueError('Unexpected Qwen3.5-9B recurrent/KV interface')

    def generate(self, prompt, max_new_tokens):
        import numpy as np

        ids = self.tokenizer.encode(render(prompt), add_special_tokens=False).ids
        if not 1 <= max_new_tokens <= 64 or len(ids) + max_new_tokens > 512:
            raise ValueError('Use 1–64 new tokens within a 512-token total budget')
        feeds = {key: np.zeros(shape, np.float16) for key, shape in self.shapes.items()}
        step = np.array([ids], np.int64)
        offset = 0
        generated = []
        for _ in range(max_new_tokens):
            end = offset + step.shape[1]
            feeds.update(input_ids=step, attention_mask=np.ones((1, end), np.int64),
                         position_ids=np.tile(np.arange(offset, end, dtype=np.int64), (3, 1, 1)))
            logits, *state = self.model.run(None, feeds)
            token = int(np.argmax(logits[0, -1]))
            generated.append(token)
            if token in self.stop:
                break
            feeds.update(zip(self.names, state, strict=True))
            offset = end
            step = np.array([[token]], np.int64)
        return {'prompt': prompt, 'input_ids': ids, 'generated_ids': generated, 'text': self.tokenizer.decode(generated)}


def reference(source, cases):
    import torch
    from safetensors import safe_open
    from transformers import AutoTokenizer, Qwen3_5Config, Qwen3_5ForCausalLM
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

    torch.set_num_threads(3)
    config = Qwen3_5Config.from_pretrained(source, local_files_only=True).text_config
    config._attn_implementation = 'eager'
    with torch.device('meta'):
        model = Qwen3_5ForCausalLM(config)
    index = json.loads((source / 'model.safetensors.index.json').read_text())['weight_map']
    shards = {n: safe_open(source / n, framework='pt', device='cpu') for n in set(index.values())}
    weights = {}
    for name, file in index.items():
        if name.startswith(('model.visual.', 'mtp.')):
            continue
        key = name.replace('model.language_model.', 'model.', 1)
        weights[key] = shards[file].get_tensor(name)
    model.load_state_dict(weights, strict=True, assign=True)
    model.model.rotary_emb = Qwen3_5TextRotaryEmbedding(config)
    model.eval()

    class FloatLayer(torch.nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.layer = layer

        def forward(self, *args, **kwargs):
            # Materialize just one layer in FP32. Keep the ranked BF16 weights mapped.
            params = {name: p.float() for name,p in self.layer.named_parameters()}
            return torch.func.functional_call(self.layer, params, args, kwargs)

    for i, layer in enumerate(model.model.layers):
        model.model.layers[i] = FloatLayer(layer)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    for row in cases:
        original = tokenizer.apply_chat_template([{'role':'user','content':row['prompt']}], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=False)
        if original != render(row['prompt']) or tokenizer.encode(original, add_special_tokens=False) != row['input_ids']:
            raise ValueError('Ranked tokenizer or chat template differs')
        ids = row['input_ids'] + row['generated_ids'][:-1]
        with torch.inference_mode():
            embeddings = model.model.embed_tokens(torch.tensor([ids])).float()
            hidden = model.model(inputs_embeds=embeddings, use_cache=False).last_hidden_state[:,len(row['input_ids'])-1:]
            # Keep the two-billion-byte native vocabulary head on disk between chunks.
            logits = torch.cat([torch.nn.functional.linear(hidden, block.float())
                                for block in model.lm_head.weight.split(1024)], dim=-1)
        expected = logits[0].argmax(-1).tolist()
        row['native_ids_on_prefix'] = expected
        if expected != row['generated_ids'] or expected[-1] not in (config.eos_token_id,tokenizer.eos_token_id):
            raise ValueError(f'Quantized Qwen9B disagreed with the ranked model for {row["prompt"]!r}: {expected} vs {row["generated_ids"]}')
    return {'fixtures': cases, 'source_text_tensors': len(weights), 'reference_precision': 'FP32 on original BF16 text weights'}


def build(source, output):
    compared = prepare(source, output)
    with tempfile.TemporaryDirectory() as folder:
        proof = Path(folder) / 'proof.json'
        for phase in ('--qualify-onnx', '--qualify-native'):
            subprocess.run([sys.executable, '-I', '-B', __file__, phase, str(source), str(output), str(proof)], check=True)
        data = json.loads(proof.read_text())
    return {**data, 'scope':'single-turn text generation, thinking disabled, CPU INT4',
            'matched_source_scales': compared, 'versions':{n:version(n) for n in ('torch','transformers','onnxruntime','tokenizers')}}


def main():
    if sys.argv[1:2] in (['--qualify-onnx'], ['--qualify-native']):
        mode, src, dst, proof = sys.argv[1:]
        if mode == '--qualify-onnx':
            decoder = Decoder(Path(dst))
            data = [decoder.generate(prompt, 6) for prompt in PROMPTS]
        else:
            data = reference(Path(src), json.loads(Path(proof).read_text()))
        Path(proof).write_text(json.dumps(data))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prompt', required=True)
    parser.add_argument('--max-new-tokens', type=int, default=16)
    args = parser.parse_args()
    print(json.dumps(Decoder(Path(__file__).parent).generate(args.prompt, args.max_new_tokens), ensure_ascii=False))


if __name__ == '__main__':
    main()

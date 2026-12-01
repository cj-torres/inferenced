"""Export reviewed Qwen checkpoints as INT4 ONNX and compare independent greedy predictions."""
import json
from importlib.metadata import distribution, version
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

PROMPTS = (
    'Answer with one word. What is the capital of France?',
    'Answer with only the integer. What is 7 times 8?',
    'Write a short sentence about the planet Mars.',
    'What comes next in this sequence? red, green, blue, red, green,',
)


class StreamingProjections:
    """Quantize weights during graph construction using the pinned ORT CPU packer."""

    def make_matmul_float(self, matmul, name, root_input, **kwargs):
        import numpy as np
        import torch
        from onnxruntime.capi._pybind_state import quantize_matmul_4bits

        weight = matmul.weight.detach()
        outputs, inputs = weight.shape
        block = self.quant_attrs['matmul_block_size']
        if inputs % block or self.quant_attrs['bits'] != 4:
            raise ValueError('Unexpected projection dimensions or precision')
        blocks = inputs // block
        packed = np.empty((outputs, blocks, block // 2), np.uint8)
        scales = np.empty((outputs, blocks), np.float32)
        zeros = np.zeros((outputs, (blocks + 1) // 2), np.uint8)
        symmetric = self.quant_attrs['is_symmetric']
        # Each output channel has its own blocks. Limit the FP32 conversion to 512
        # output channels at a time, including for the large vocabulary projection.
        for start in range(0, outputs, 512):
            region = slice(start, min(start + 512, outputs))
            values = weight[region].T.float().contiguous().numpy()
            quantize_matmul_4bits(packed[region], values, scales[region], zeros[region],
                                 block, values.shape[1], inputs, symmetric)
        layer = SimpleNamespace(qweight=torch.from_numpy(packed), scales=torch.from_numpy(scales),
                                bits=4, group_size=block, in_features=inputs, out_features=outputs)
        if not symmetric:
            layer.qzeros = torch.from_numpy(zeros)
        return self.make_matmul_nbits(layer, name, root_input, **kwargs)

    def to_nbits(self):
        nodes = list(self.model.graph)
        if not any(node.op_type == 'MatMulNBits' for node in nodes) or any(
            node.op_type == 'MatMul' and node.inputs[1].const_value is not None for node in nodes
        ):
            raise ValueError('The Qwen graph contains an unexpected unquantized projection')
        return self.model


def finalize_graph(path):
    import onnx

    model = onnx.load(path, load_external_data=False)
    standard, = (imp for imp in model.opset_import if not imp.domain)
    if standard.version != 22:
        raise ValueError('Unexpected GenAI ONNX opset')
    standard.version = 23
    names = {tensor.name for tensor in model.graph.initializer}
    aliases = {'lm_head.MatMul.weight_Q4':'lm_head.MatMulNBits.qweight',
               'lm_head.MatMul.weight_scales':'lm_head.MatMulNBits.scales',
               'lm_head.MatMul.weight_zero_points':'lm_head.MatMulNBits.qzeros'}
    for node in model.graph.node:
        if not node.domain and node.op_type == 'SimplifiedLayerNormalization':
            # The Qwen graphs only use its one-output RMS normalization form.
            if len(node.output) != 1 or len(node.input) != 2:
                raise ValueError('Unexpected normalization operation')
            node.op_type = 'RMSNormalization'
        # The upstream builder's tied gather expects names from its graph-wide pass.
        for index, name in enumerate(node.input):
            if name in aliases and name not in names:
                replacement = aliases[name]
                if replacement not in names:
                    raise ValueError('Tied Qwen projection weight is absent')
                node.input[index] = replacement
    onnx.save(model, path)
    onnx.checker.check_model(str(path))


def export(source, output):
    import torch

    if version('onnxruntime-genai') != '0.20.0' or version('onnxruntime') != '1.32.0':
        raise ValueError('The INT4 build requires onnxruntime-genai 0.20.0 with onnxruntime 1.32.0')
    module_path = distribution('onnxruntime-genai').locate_file('onnxruntime_genai/models')
    # The pinned wheel uses script-relative absolute imports throughout its builder.
    sys.path.insert(0, str(module_path))
    import builder

    architecture, = json.loads((source/'config.json').read_text())['architectures']
    loader = {'Qwen3ForCausalLM':'Qwen3Model', 'Qwen2ForCausalLM':'QwenModel'}[architecture]
    upstream = getattr(builder, loader)
    class StreamingQwen(StreamingProjections, upstream):
        pass
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    # This invocation runs in its own interpreter with the offline source mount.
    setattr(builder, loader, StreamingQwen)
    with tempfile.TemporaryDirectory() as cache:
        args = (None, str(source), str(output), 'int4', 'cpu', cache)
        options = builder.parse_extra_options(*args, None)
        builder.create_model(*args, **options)
    finalize_graph(output/'model.onnx')


def native_reference(source, path):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False, padding_side='left')
    prompts = [tokenizer.apply_chat_template([{'role':'user','content':prompt}], tokenize=False,
                                              add_generation_prompt=True, enable_thinking=False) for prompt in PROMPTS]
    batch = tokenizer(prompts, return_tensors='pt', padding=True, add_special_tokens=False)
    model = AutoModelForCausalLM.from_pretrained(source, local_files_only=True, trust_remote_code=False,
                                                 use_safetensors=True, dtype=torch.bfloat16).eval()
    with torch.inference_mode():
        result = model.generate(**batch, max_new_tokens=6, do_sample=False, return_dict_in_generate=True,
                                output_scores=True, pad_token_id=tokenizer.pad_token_id)
    rows = []
    for index, prompt in enumerate(PROMPTS):
        generated = result.sequences[index,batch.input_ids.shape[1]:].tolist()
        end = next((i + 1 for i, token in enumerate(generated) if token in (tokenizer.eos_token_id, tokenizer.pad_token_id)), len(generated))
        rows.append({'prompt':prompt, 'input_ids':batch.input_ids[index][batch.attention_mask[index].bool()].tolist(),
                     'expected_ids':generated[:end], 'first_top5':result.scores[0][index].topk(5).indices.tolist()})
    path.write_text(json.dumps({'engine':'Transformers CPU BF16 greedy', 'transformers':transformers.__version__,
                                'torch':torch.__version__, 'cases':rows}, allow_nan=False))


def qualify(output, reference):
    import numpy as np
    import onnxruntime_genai as og

    config = og.Config(str(output))
    config.overlay(json.dumps({'model':{'decoder':{'session_options':{'intra_op_num_threads':2,'inter_op_num_threads':1}}}}))
    model = og.Model(config)
    tokenizer = og.Tokenizer(model)
    # Use Qwen's published non-thinking option to compare the actual answer tokens.
    template = '{%- set enable_thinking = false -%}' + (output/'chat_template.jinja').read_text()
    first_exact = 0
    for row in reference['cases']:
        rendered = tokenizer.apply_chat_template(json.dumps([{'role':'user','content':row['prompt']}]), template_str=template)
        ids = list(tokenizer.encode(rendered))
        if ids != row['input_ids']:
            raise ValueError('GenAI chat template or prompt tokenization differs from the original model')
        params = og.GeneratorParams(model)
        params.set_search_options(do_sample=False, max_length=len(ids) + 6)
        generator = og.Generator(model, params)
        generator.append_tokens(np.asarray(ids, np.int32))
        actual = []
        while not generator.is_done():
            generator.generate_next_token()
            actual.append(int(generator.get_next_tokens()[0]))
        if not actual or actual[0] not in row['first_top5']:
            raise ValueError('First INT4 token fell outside the native checkpoint’s top five')
        expected = row['expected_ids']
        first_exact += actual[0] == expected[0]
        row['generated_ids'] = actual
        row['common_prefix_tokens'] = next((i for i,(a,b) in enumerate(zip(actual,expected)) if a != b), min(len(actual),len(expected)))
        row['generated_text'] = tokenizer.decode(actual)
    if first_exact < 3:
        raise ValueError('Fewer than three of four greedy first tokens matched the native checkpoint')
    return {**reference,'first_tokens_exact':first_exact,'quantization':'INT4 blockwise weight-only',
            'onnxruntime_genai':og.__version__}


def build(source, output):
    # Each peak (native reference, conversion, ORT decoding) has a separate lifetime.
    with tempfile.TemporaryDirectory() as temporary:
        ref = Path(temporary)/'native.json'
        for phase, destination in [('reference', ref), ('export', output)]:
            subprocess.run([sys.executable, '-I', '-B', __file__, phase, str(source), str(destination)], check=True)
        return qualify(output, json.loads(ref.read_text()))


if __name__ == '__main__':
    action, source, destination = sys.argv[1:]
    {'reference':native_reference, 'export':export}[action](Path(source), Path(destination))

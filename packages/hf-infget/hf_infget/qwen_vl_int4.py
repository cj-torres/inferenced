"""Run single-image, single-turn Qwen CPU inference from the pinned ONNX conversion."""
import argparse
import json
from pathlib import Path


def answer(model, tokenizer, processor, template, prompt, image, max_tokens):
    import onnxruntime_genai as og

    import struct

    if not prompt.strip() or len(prompt) > 512 or not 1 <= max_tokens <= 64:
        raise ValueError("Supply a prompt of 1–512 characters and a generation budget of 1–64 tokens")
    with image.open("rb") as stream:
        header = stream.read(24)
    if len(header) != 24 or header[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR":
        raise ValueError("Supply a PNG image")
    if any(n < 32 or n > 512 for n in struct.unpack(">II", header[16:24])):
        raise ValueError("Supply a PNG with width and height in the range 32–512")
    messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': prompt}]}]
    formatted = tokenizer.apply_chat_template(json.dumps(messages), template_str=template)
    inputs = processor(formatted, images=og.Images.open(str(image)))
    params = og.GeneratorParams(model)
    params.set_search_options(max_length=1024, do_sample=False)
    generator = og.Generator(model, params)
    generator.set_inputs(inputs)
    ids = []
    while len(ids) < max_tokens and not generator.is_done():
        generator.generate_next_token()
        ids.append(int(generator.get_next_tokens()[0]))
    return {'text': tokenizer.decode(ids).strip(), 'generated_ids': ids}


def load(root):
    import onnxruntime_genai as og

    model = og.Model(str(root))
    template = None
    if json.loads((root / "config.json").read_text())["model_type"] == "qwen3_5":
        template = "{%- set enable_thinking = false -%}" + (root / "chat_template.jinja").read_text()
    return model, og.Tokenizer(model), model.create_multimodal_processor(), template


def picture(rgb):
    """Encode the solid 256-pixel square used for a known-answer visual check."""
    import struct
    import zlib

    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data)))

    header = struct.pack(">2I5B", 256, 256, 8, 2, 0, 0, 0)
    pixels = (b"\x00" + bytes(rgb) * 256) * 256
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b"")


def check_identity(source, converted):
    import hashlib
    import onnx
    from tokenizers import Tokenizer

    original = json.loads((source / "config.json").read_text())
    peer = json.loads((converted / "config.json").read_text())
    if original["model_type"] != peer["model_type"]:
        raise ValueError("Mismatched model types")
    for group, names in (("text_config", ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "vocab_size")),
                         ("vision_config", ("depth", "hidden_size", "patch_size", "spatial_merge_size", "num_heads"))):
        if any(original[group][name] != peer[group][name] for name in names):
            raise ValueError("Source and converted model dimensions differ")
    base_vocab = Tokenizer.from_file(str(source / "tokenizer.json")).get_vocab()
    if base_vocab != Tokenizer.from_file(str(converted / "tokenizer.json")).get_vocab():
        raise ValueError("The ONNX tokenizer vocabulary differs from the ranked checkpoint")
    # Hashes are the FP32 representation of BF16 normalization tensors from the
    # ranked source's model.language_model.layers at three depths.
    width = original["text_config"]["hidden_size"]
    if original["model_type"] == "qwen3_5":
        # The native Qwen3.8 RMS layer adds one at BF16 precision before conversion to FP32.
        expected = {
        "model.layers.0.input_layernorm.weight": "3c719edd53b7b044781b37883b84f9fff22dcec891fb760f701d1231edaae86b",
        "model.layers.0.post_attention_layernorm.weight": "aab5b364eb941e8f3c62a709d55a781bcab8273feb163a09a1309048471f6ae8",
        "model.layers.31.input_layernorm.weight": "27f0f6b3cfc7d3e3003cf0fa37a41d43a2e259172ca6f80fa60cbeba5a88f943",
        "model.layers.31.post_attention_layernorm.weight": "17539f6aed31bd88c44723d4a8cd5824fc04a4a4312a3a1021494a7fadebf2f5",
        "model.layers.63.input_layernorm.weight": "86fb52d5fc77059fa1d8b1013dc8c56453ecad9b833c39fa8ff6f485d1174e1f",
        "model.layers.63.post_attention_layernorm.weight": "fd2e8b15e7acf823b89118c0a86f1690fcfdb7850fd180c837027cee2b8dea7d"
    }
    else:
        expected = {
        "model.layers.0.input_layernorm.weight": "363c707765447b2d78a3e2d3da274cd1c2c42566a76f714151bcacd7fe0eb61c",
        "model.layers.0.post_attention_layernorm.weight": "934dbfd831914f4a9d33155a07e15766a5af1d6c6d87333ee1344556d9718c6f",
        "model.layers.17.input_layernorm.weight": "e317472adc87369baa541a8a082ff1227c322467195b230118af3adf3dccd832",
        "model.layers.17.post_attention_layernorm.weight": "94272a884d147f24f731d9040867aed3013d40386b4a8d02f48dfe57adf92bcc",
        "model.layers.35.input_layernorm.weight": "f61d18d2f8ad47cd49708c949f01ad808c7901511aa2d0348ce3a83bfc7ffe87",
        "model.layers.35.post_attention_layernorm.weight": "8dd54abac4343f325cfad4012b603272e71c233064b369b3b6103520b740cd28"
    }
    graph = onnx.load(str(converted / "text.onnx"), load_external_data=False)
    tensors = {t.name: t for t in graph.graph.initializer}
    with (converted / "text.onnx.data").open("rb") as weights:
        for name, digest in expected.items():
            tensor = tensors[name]
            info = {field.key: field.value for field in tensor.external_data}
            if tensor.data_type != onnx.TensorProto.FLOAT or list(tensor.dims) != [width] or info.get("location") != "text.onnx.data" or int(info["length"]) != 4 * width:
                raise ValueError("Unexpected layout for " + name)
            weights.seek(int(info["offset"]))
            if hashlib.sha256(weights.read(4 * width)).hexdigest() != digest:
                raise ValueError("Original checkpoint tensor differed for " + name)
    return {"vocabulary_entries": len(base_vocab), "source_tensor_sha256": expected}


def build(source, output):
    import shutil
    import tempfile

    model_type = json.loads((source / "config.json").read_text())["model_type"]
    converted = source / "converted"
    if model_type == "qwen3_vl":
        converted = converted / "onnxruntime/cpu_and_mobile/cpu-int4-rtn-block-32"
    elif model_type != "qwen3_5":
        raise ValueError("Unsupported Qwen conversion")
    proof = check_identity(source, converted)
    for item in converted.iterdir():
        shutil.copyfile(item, output / item.name)
    import onnx

    path = output / "text.onnx"
    graph = onnx.load(path, load_external_data=False)
    standard, = (item for item in graph.opset_import if not item.domain)
    nodes = [n for n in graph.graph.node if not n.domain and n.op_type == "SimplifiedLayerNormalization"]
    if standard.version != 21 or len(nodes) != (81 if model_type == "qwen3_5" else 73):
        raise ValueError("Unexpected decoder revision for RMS normalization")
    for node in nodes:
        if len(node.input) != 2 or len(node.output) != 1:
            raise ValueError("Unsupported decoder normalization interface")
        node.op_type = "RMSNormalization"
    standard.version = 23
    onnx.save(graph, path)
    state = load(output)
    prompt = "What color fills the image? Answer with one word."
    results = []
    with tempfile.TemporaryDirectory() as work:
        image = Path(work) / "square.png"
        for color, rgb in (("red", (255, 0, 0)), ("blue", (0, 0, 255))):
            image.write_bytes(picture(rgb))
            result = answer(*state, prompt, image, 6)
            if result["text"].strip(".!").lower() != color:
                raise ValueError(f"Expected {color} for visual fixture, received {result}")
            results.append({"expected": color, **result})
    return {**proof, "known_answer_cases": results, "prompt": prompt,
            "graph_rewrite": f"{len(nodes)} default-domain RMS normalization nodes standardized to opset 23",
            "scope": "Single-image CPU INT4 generation. Compared with known image labels. Native BF16 logit parity is untested."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundle', type=Path)
    p.add_argument('--image', required=True, type=Path)
    p.add_argument('--prompt', required=True)
    p.add_argument('--max-new-tokens', type=int, default=16, choices=range(1,65), metavar='1..64')
    args = p.parse_args()
    state = load(args.bundle)
    print(json.dumps(answer(*state, args.prompt, args.image, args.max_new_tokens)))


if __name__ == '__main__':
    main()

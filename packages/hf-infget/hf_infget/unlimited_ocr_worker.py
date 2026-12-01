"""Build and qualify the single-global-view Baidu Unlimited-OCR CPU recipe."""
import hashlib
import importlib
import json
from pathlib import Path
import runpy
import shutil
import sys
import types


def decoder_graphs(output):
    """Emit ONNX matrix kernels shared by all layers and selected sparse experts."""
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper, save

    f32, i64 = TensorProto.FLOAT, TensorProto.INT64
    nodes = []
    constants = []

    def op(name, inputs, out, **attrs):
        nodes.append(helper.make_node(name, inputs.split(), out.split(), **attrs))

    def constant(name, value, dtype):
        constants.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), name))

    def write(name, inputs, outputs):
        def info(arg):
            key, shape = arg
            return helper.make_tensor_value_info(key, i64 if key == "selected" else f32, shape)
        graph = helper.make_graph(nodes, name, list(map(info, inputs.items())), list(map(info, outputs.items())), constants)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
        save(model, output / (name + ".onnx"))
        nodes.clear()
        constants.clear()

    def linear(x, weight, out):
        op("Gemm", f"{x} {weight}", out, transB=1)

    def norm(x, weight, out):
        op("Mul", f"{x} {x}", out + "_square")
        op("ReduceMean", out + "_square", out + "_mean", axes=[-1], keepdims=1)
        op("Add", out + "_mean eps", out + "_variance")
        op("Sqrt", out + "_variance", out + "_scale")
        op("Div", f"{x} {out}_scale", out + "_unit")
        op("Mul", f"{out}_unit {weight}", out)

    hidden = ["tokens", 1280]
    cache = [10, "past", 128]
    constant("eps", 1e-6, np.float32)
    constant("heads", [-1, 10, 128], np.int64)
    constant("joined", [-1, 1280], np.int64)
    constant("scale", np.sqrt(128), np.float32)
    norm("x", "input_norm", "xn")
    for projection in ("q", "k", "v"):
        linear("xn", projection, projection + "_projection")
        op("Reshape", projection + "_projection heads", projection + "_shaped")
        op("Transpose", projection + "_shaped", projection + "_heads", perm=[1, 0, 2])
        if projection != "v":
            op("Split", projection + "_heads", f"{projection}_left {projection}_right", axis=-1)
            op("Neg", projection + "_right", projection + "_neg")
            op("Concat", f"{projection}_neg {projection}_left", projection + "_rot", axis=-1)
            op("Mul", projection + "_heads cos", projection + "_c")
            op("Mul", projection + "_rot sin", projection + "_s")
            op("Add", f"{projection}_c {projection}_s", projection + "_rope")
    op("Concat", "prior_k k_rope", "key", axis=1)
    op("Concat", "prior_v v_heads", "value", axis=1)
    op("Transpose", "key", "kt", perm=[0, 2, 1])
    op("MatMul", "q_rope kt", "qk")
    op("Div", "qk scale", "scaled")
    op("Add", "scaled mask", "masked")
    op("Softmax", "masked", "prob", axis=-1)
    op("MatMul", "prob value", "weighted")
    op("Transpose", "weighted", "per_token", perm=[1, 0, 2])
    op("Reshape", "per_token joined", "attended")
    linear("attended", "o", "projected")
    op("Add", "x projected", "residual")
    norm("residual", "post_norm", "normalized")
    matrices = {k: [1280, 1280] for k in ("q", "k", "v", "o")}
    write("attention", {"x": hidden, **matrices, "input_norm": [1280], "post_norm": [1280],
                        "prior_k": cache, "prior_v": cache, "cos": ["tokens", 128],
                        "sin": ["tokens", 128], "mask": ["tokens", "total"]},
          {"residual": hidden, "normalized": hidden, "key": [10, "total", 128], "value": [10, "total", 128]})

    linear("x", "gate", "g")
    linear("x", "up", "u")
    op("Sigmoid", "g", "sigmoid")
    op("Mul", "g sigmoid", "silu")
    op("Mul", "silu u", "activated")
    linear("activated", "down", "y")
    write("ffn", {"x": hidden, "gate": ["width", 1280], "up": ["width", 1280], "down": [1280, "width"]},
          {"y": hidden})

    constant("count", [6], np.int64)
    linear("x", "gate", "logits")
    op("Softmax", "logits", "prob", axis=-1)
    # This checkpoint keeps the original full-softmax probabilities; it does
    # not renormalize the six selected values.
    op("TopK", "prob count", "scores selected", axis=-1, largest=1, sorted=1)
    write("router", {"x": hidden, "gate": [64, 1280]}, {"scores": ["tokens", 6], "selected": ["tokens", 6]})

    constant("last", [-1], np.int64)
    constant("experts", [1], np.int64)
    op("Unsqueeze", "scores last", "w")
    op("Mul", "routed w", "weighted")
    op("ReduceSum", "weighted experts", "sum", keepdims=0)
    op("Add", "sum shared", "mixture")
    op("Add", "residual mixture", "y")
    write("combine", {"routed": ["tokens", 6, 1280], "scores": ["tokens", 6], "shared": hidden,
                      "residual": hidden}, {"y": hidden})

    constant("eps", 1e-6, np.float32)
    norm("x", "norm", "normalized")
    linear("normalized", "head", "logits")
    write("head", {"x": [1, 1280], "norm": [1280], "head": [129280, 1280]}, {"logits": [1, 129280]})


def source_modules(source):
    # The build uses just these reviewed Python files from Baidu's fixed MIT
    # revision. No auto-loader or source-supplied module name is consulted.
    pins = {"deepencoder.py": "0ae2fb6d1e5ae8cf100fc32f854830acd08c821a0a1f23a94a76588c222ddcf2",
            "configuration_deepseek_v2.py": "b8470dd616ba8745fce6e27b093aef73a098863cc891b2477dcf9326a36000f7",
            "modeling_deepseekv2.py": "74e36e6bd0ba7bc565ef76464a99baa8e6bccb710ae9c1007b54ac30b855fa4c"}
    for name, expected in pins.items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Unexpected native reference module " + name)
    package = types.ModuleType("ranked_unlimited_ocr")
    package.__path__ = [str(source)]
    sys.modules[package.__name__] = package
    return (importlib.import_module(package.__name__ + ".deepencoder"),
            importlib.import_module(package.__name__ + ".modeling_deepseekv2"))


def fixtures():
    from PIL import Image, ImageDraw, ImageFont
    result = {}
    for word in ("SUN", "MOON"):
        page = Image.new("RGB", (768, 512), "white")
        ImageDraw.Draw(page).text((64, 160), word, font=ImageFont.load_default(size=96), fill="black")
        result[word] = page
    return result


def reference_vision(module, weights, pages):
    import torch
    from easydict import EasyDict
    from torchvision.transforms.functional import normalize, to_tensor
    from PIL import ImageOps

    with torch.device("meta"):
        sam = module.build_sam_vit_b()
        clip = module.build_clip_l()
        projector = module.MlpProjector(EasyDict(projector_type="linear", input_dim=2048, n_embed=1280))
    for network, name in ((sam, "sam_model"), (clip, "vision_model"), (projector, "projector")):
        prefix = "model." + name + "."
        state = {k[len(prefix):]: weights.get_tensor(k).float() for k in weights.keys() if k.startswith(prefix)}
        if network is clip:
            state["embeddings.position_ids"] = torch.arange(clip.embeddings.num_positions)[None]
        network.load_state_dict(state, strict=True, assign=True)
        network.eval()
    result = {}
    for word, page in pages.items():
        image = normalize(to_tensor(ImageOps.pad(page, (1024, 1024), color=(127, 127, 127))),
                          [0.5] * 3, [0.5] * 3)[None]
        patches = sam(image)
        context = clip(image, patches)[:, 1:]
        result[word] = projector(torch.cat((context, patches.flatten(2).transpose(1, 2)), dim=-1)).numpy()
    return result


def write_weights(weights, output):
    index = {}
    with (output / "decoder.f32").open("wb") as stream:
        for name in weights.keys():
            if name.startswith(("model.sam_model.", "model.vision_model.", "model.projector.")):
                continue
            array = weights.get_tensor(name).float().numpy().astype("<f4", copy=False)
            index[name] = [stream.tell(), list(array.shape)]
            array.tofile(stream)
    (output / "weights.json").write_text(json.dumps(index))
    return len(index)


def reference_text(module, source, weights, visual):
    import torch
    from tokenizers import Tokenizer
    from transformers.cache_utils import DynamicCache
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

    config = module.DeepseekV2Config.from_json_file(source / "config.json")
    config._attn_implementation = "eager"
    with torch.device("meta"):
        model = module.DeepseekV2ForCausalLM(config)
    # Read Baidu's own original tensors separately from the ONNX runtime's
    # working representation. Restore native nonpersistent RoPE buffers on CPU.
    model.load_state_dict({k: weights.get_tensor(k).float() for k in model.state_dict()},
                          strict=True, assign=True)
    for layer in model.model.layers:
        layer.self_attn.rotary_emb = LlamaRotaryEmbedding(config=config)
    model.eval()
    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    ids = tokenizer.encode("document parsing.", add_special_tokens=False).ids
    newline = weights.get_tensor("model.image_newline").float().expand(16, 1, -1)
    separator = weights.get_tensor("model.view_seperator").float()[None]
    result = {}
    for word, encoding in visual.items():
        grid = torch.cat((torch.from_numpy(encoding).reshape(16, 16, 1280), newline), 1)
        x = torch.cat((model.model.embed_tokens(torch.tensor([0])), grid.reshape(272, 1280), separator,
                       model.model.embed_tokens(torch.tensor(ids))), 0)[None]
        tokens = []
        cache = DynamicCache()
        for _ in range(64):
            h = model.model(inputs_embeds=x, past_key_values=cache, use_cache=True).last_hidden_state
            token = int(model.lm_head(h[:, -1]).argmax())
            tokens.append(token)
            if token == 1:
                break
            x = model.model.embed_tokens(torch.tensor([[token]]))
        result[word] = tokens
    return result


def build(source, output):
    import gc
    from importlib.metadata import version
    import numpy as np
    from safetensors import safe_open
    import torch

    runtime = Path("/ocr_runtime.py")
    api = runpy.run_path(str(runtime))
    native_vision, native_text = source_modules(source)
    torch.set_num_threads(4)
    pages = fixtures()
    with safe_open(source / "model.safetensors", framework="pt") as weights, torch.inference_mode():
        visual = reference_vision(native_vision, weights, pages)
        count = write_weights(weights, output)
        expected = reference_text(native_text, source, weights, visual)
    gc.collect()
    decoder_graphs(output)
    shutil.copyfile(source / "published-encoder/deepencoder_fp32.onnx", output / "vision.onnx")
    shutil.copyfile(source / "tokenizer.json", output / "tokenizer.json")
    shutil.copyfile(source / "LICENSE", output / "LICENSE")
    shutil.copyfile(runtime, output / "ocr.py")
    reader = api["Reader"](output)
    cases = []
    for word, page in pages.items():
        image = reader.sessions["vision"].run(None, {"pixel_values": api["pixels"](page)})[0]
        error = float(np.max(np.abs(image - visual[word])))
        actual = reader.decode(image, 64)
        if error > 1e-3 or actual["token_ids"] != expected[word] or actual["text"].strip() != word or actual["finish"] != "eos":
            raise ValueError(f"OCR qualification failed for {word}: vision max_abs={error}, text={actual}")
        cases.append({"page_text": word, "vision_max_abs": error, "visual_values": int(image.size), **actual})
    digests = {}
    for name in ("decoder.f32", "weights.json", "tokenizer.json", "ocr.py"):
        with (output / name).open("rb") as stream:
            digests[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"engine": "Baidu SAM, CLIP, projector and native DeepseekV2ForCausalLM in PyTorch FP32",
            "view": "one globally padded 1024x1024 image", "greedy_token_limit": 128, "decoder_tensors": count,
            "assets_sha256": digests, "cases": cases,
            "software": {v: version(v) for v in ("torch", "torchvision", "transformers", "onnxruntime", "Pillow", "tokenizers")}}

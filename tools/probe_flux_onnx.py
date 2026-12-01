"""Export and compare one real component of FLUX.2 Klein base 4B + PXART4 on CPU.

Pass a local BFL base snapshot and, for denoiser blocks, the original PXART4
pixelart_lora.safetensors. Each invocation writes a single optional FP32 graph.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import onnx
import onnxruntime as ort
import torch
from diffusers import AutoencoderKLFlux2
from diffusers.loaders.lora_conversion_utils import _convert_non_diffusers_flux2_lora_to_diffusers
from diffusers.models.transformers import transformer_flux2 as flux
from safetensors import safe_open


def require_hash(path, expected):
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected content for {path.name}")


class VAEStep(torch.nn.Module):
    def __init__(self, vae, encode):
        super().__init__()
        self.vae = vae
        self.encode = encode

    def forward(self, value):
        if self.encode:
            return self.vae.encode(value).latent_dist.mode()
        return self.vae.decode(value, return_dict=False)[0]


class DenoiserStep(torch.nn.Module):
    def __init__(self, block, dual):
        super().__init__()
        self.block = block
        self.dual = dual

    def forward(self, *values):
        if self.dual:
            image, text, image_mod, text_mod, cos, sin = values
            return self.block(image, text, image_mod, text_mod, (cos, sin))
        image, modulation, cos, sin = values
        return self.block(image, None, modulation, (cos, sin))


class AdaptedLinear(torch.nn.Module):
    def __init__(self, linear, a, b):
        super().__init__()
        self.linear = linear
        self.register_buffer("a", a)
        self.register_buffer("b", b)

    def forward(self, x):
        return self.linear(x) + (x @ self.a.T) @ self.b.T


class ExportRMSNorm(torch.nn.Module):
    def __init__(self, norm):
        super().__init__()
        self.eps = norm.eps
        self.register_buffer("weight", norm.weight)

    def forward(self, x):
        return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + self.eps) * self.weight


def export_rotary(x, freqs, sequence_dim):
    if sequence_dim != 1:
        raise ValueError("Expected per-sequence rotary positions")
    cos, sin = freqs
    rotated = torch.stack((-x[..., 1::2], x[..., ::2]), dim=-1).flatten(-2)
    return (x.float() * cos[None, :, None, :] + rotated.float() * sin[None, :, None, :]).to(x.dtype)


def outputs(module, cases):
    rows = []
    for case in cases:
        result = module(*case)
        tensors = result if isinstance(result, tuple) else (result,)
        rows.append([value.numpy() for value in tensors])
    return rows


def vae_component(base, encode):
    require_hash(base / "vae" / "diffusion_pytorch_model.safetensors",
                 "ca70d2202afe6415bdbcb8793ba8cd99fd159cfe6192381504d6c4d3036e0f04")
    vae = AutoencoderKLFlux2.from_pretrained(base / "vae", local_files_only=True, torch_dtype=torch.float32)
    model = VAEStep(vae.eval(), encode)
    shapes = [(1, 3, 64, 64), (1, 3, 64, 80)] if encode else [(1, 32, 8, 8), (1, 32, 8, 10)]
    cases = [(torch.randn(shape),) for shape in shapes]
    axes = {"x": {2: "height", 3: "width"}, "y": {2: "out_height", 3: "out_width"}}
    return model, cases, ["x"], ["y"], axes, outputs(model, cases)


def block_component(base, adapter, dual):
    weights = base / "transformer" / "diffusion_pytorch_model.safetensors"
    require_hash(weights, "e109674697ffa1a3983126e32512f5428a9442bd8df59f9c95566ee90a473bb6")
    require_hash(adapter, "eec52255dd0611861def82a2a7c8b0439a4b0748a77ca55802a097013176564a")
    block_name = "transformer_blocks.0." if dual else "single_transformer_blocks.0."
    adapter_name = "diffusion_model." + ("double_blocks.0." if dual else "single_blocks.0.")
    block_type = flux.Flux2TransformerBlock if dual else flux.Flux2SingleTransformerBlock
    with torch.device("meta"):
        block = block_type(3072, 24, 128)
    with safe_open(weights, framework="pt") as source:
        state = {k[len(block_name):]: source.get_tensor(k).float() for k in source.keys() if k.startswith(block_name)}
    block.load_state_dict(state, assign=True)
    del state
    model = DenoiserStep(block, dual).eval()
    cases = []
    for image_length, text_length in [(7, 4), (10, 7)]:
        length = image_length + text_length
        angles = torch.randn(length, 128)
        if dual:
            values = (torch.randn(1, image_length, 3072), torch.randn(1, text_length, 3072),
                      torch.randn(1, 18432) * 0.1, torch.randn(1, 18432) * 0.1)
        else:
            values = (torch.randn(1, length, 3072), torch.randn(1, 9216) * 0.1)
        cases.append((*values, angles.cos(), angles.sin()))
    original = outputs(model, cases)
    with safe_open(adapter, framework="pt") as source:
        pairs = _convert_non_diffusers_flux2_lora_to_diffusers(
            {k: source.get_tensor(k).float() for k in source.keys() if k.startswith(adapter_name)})
    prefix = "transformer." + block_name
    paths = {key.removeprefix(prefix).split(".lora_")[0] for key in pairs}
    if len(paths) != (12 if dual else 2):
        raise ValueError("Unexpected number of adapted projections")
    for path in paths:
        key = prefix + path + ".lora_"
        adapted = AdaptedLinear(block.get_submodule(path), pairs[key + "A.weight"], pairs[key + "B.weight"])
        parent_name, leaf = path.rsplit(".", 1)
        setattr(block.get_submodule(parent_name), leaf, adapted)
    reference = outputs(model, cases)
    if any(np.array_equal(y, baseline) for row, initial in zip(reference, original) for y, baseline in zip(row, initial)):
        raise ValueError("The reference adapter had no effect")
    for path in paths:
        adapted = block.get_submodule(path)
        adapted.linear.weight.addmm_(adapted.b, adapted.a)
        parent_name, leaf = path.rsplit(".", 1)
        setattr(block.get_submodule(parent_name), leaf, adapted.linear)

    norm_names = ["norm_q", "norm_k", "norm_added_q", "norm_added_k"] if dual else ["norm_q", "norm_k"]
    for name in norm_names:
        setattr(block.attn, name, ExportRMSNorm(getattr(block.attn, name)))
    axes = {"cos": {0: "total_len"}, "sin": {0: "total_len"}}
    if dual:
        names, results = ["image", "text", "image_mod", "text_mod", "cos", "sin"], ["y_text", "y_image"]
        axes.update({name: {1: "text_len"} for name in ["text", "y_text"]})
        axes.update({name: {1: "image_len"} for name in ["image", "y_image"]})
    else:
        names, results = ["image", "modulation", "cos", "sin"], ["y"]
        axes.update({name: {1: "total_len"} for name in ["image", "y"]})
    return model, cases, names, results, axes, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=["vae-encoder", "vae-decoder", "single-block", "dual-block"], required=True)
    parser.add_argument("--base", type=Path, required=True, help="Local FLUX.2-klein-base-4B Diffusers snapshot")
    parser.add_argument("--adapter", type=Path, help="Local PXART4 pixelart_lora.safetensors for either denoiser block")
    parser.add_argument("--output", type=Path, required=True, help="New ONNX file for this component")
    args = parser.parse_args()
    if args.output.exists() or (args.part.endswith("-block") and not args.adapter):
        parser.error("Choose a new output file and supply --adapter for a denoiser block")
    with TemporaryDirectory(dir=args.output.parent) as temp:
        verified = Path(temp) / "component.onnx"
        export_and_check(args, verified)
        os.link(verified, args.output)


def export_and_check(args, output):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        if args.part.startswith("vae-"):
            component = vae_component(args.base, args.part == "vae-encoder")
        else:
            component = block_component(args.base, args.adapter, args.part == "dual-block")
        model, cases, names, results, axes, reference = component
        with patch.object(flux, "apply_rotary_emb", export_rotary):
            torch.onnx.export(model, cases[0], str(output), opset_version=18, dynamo=False,
                              input_names=names, output_names=results, dynamic_axes=axes)
    onnx.checker.check_model(str(output))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(output), options, providers=["CPUExecutionProvider"])
    for values, expected in zip(cases, reference):
        feeds = {name: value.numpy() for name, value in zip(names, values)}
        for name, result, native in zip(results, session.run(results, feeds), expected):
            delta = result - native
            rms = float(np.linalg.norm(delta) / np.linalg.norm(native))
            max_abs = float(np.max(np.abs(delta)))
            if not (rms < 1e-4 and max_abs < 1e-3):
                raise ValueError(f"Parity failed for {name} at {result.shape}: {rms=}, {max_abs=}")
            print(json.dumps({"part": args.part, "output": name, "shape": result.shape,
                              "relative_rms": rms, "max_abs": max_abs}))


if __name__ == "__main__":
    main()

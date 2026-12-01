"""Build the ranked Z-Image-Turbo ONNX bundle or draw a nine-step PNG on CUDA."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile


REPOSITORY = "Comfy-Org/Z-Image-Turbo"
REVISION = "6fc90a3b1b653e935a0d175e260736de25b84df5"
COMPANION = "smile-forge/z-image-turbo-onnx"
COMPANION_REVISION = "afa4ac5b54baed391841402e7706b6cb01b555f7"
METHOD = "z-image"
PROBE_PROMPT = "A red lighthouse."


def token_ids(directory, prompt):
    from tokenizers import Tokenizer

    if not prompt.strip() or len(prompt) > 4096 or any(tag in prompt for tag in ("<|", "|>")):
        raise ValueError("Supply a plain text prompt of 1–4096 characters")
    tokenizer = Tokenizer.from_file(str(directory / "encoder/tokenizer.json"))
    # This is the upstream Qwen3 single user turn with the generation prompt enabled.
    text = "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n"
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    if len(ids) > 512:
        raise ValueError("The formatted prompt exceeds the encoder's 512-token limit")
    return ids


def session(directory, part, device):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    if device == "cpu":
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        options.add_session_config_entry("session.disable_prepacking", "1")
        name = "encoder.cpu" if part == "encoder" else part
        providers = ["CPUExecutionProvider"]
    else:
        name = part
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise ValueError("Install the optional CUDA ONNX Runtime in the sampler environment")
        providers = [("CUDAExecutionProvider", {"device_id": 0, "arena_extend_strategy": "kSameAsRequested"})]
    model = ort.InferenceSession(str(directory / part / (name + ".onnx")), options, providers=providers)
    if device == "cuda" and model.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("The CUDA execution provider did not initialize")
    return model


def sample(directory, prompt, seed, size, steps, device):
    import numpy as np

    ids = token_ids(directory, prompt)
    encoder = session(directory, "encoder", device)
    caption = encoder.run(["caption"], {"input_ids": np.array([ids], dtype=np.int64)})[0]
    del encoder
    if not np.isfinite(caption).all():
        raise ValueError("Non-finite Z-Image text conditioning")
    count = len(ids)
    padded = count + (-count % 32)
    rows = np.concatenate((caption, np.repeat(caption[:, -1:], padded - count, axis=1)), axis=1).astype(np.float16)
    positions = np.zeros((padded, 3), dtype=np.int64)
    positions[:, 0] = np.arange(1, padded + 1)
    h = size // 8
    y, x = np.indices((h // 2, h // 2), dtype=np.int64)
    image_positions = np.stack((np.full_like(y, padded + 1), y, x), axis=-1).reshape(-1, 3)
    inputs = {"image_positions": image_positions, "caption": rows, "caption_padding": np.arange(padded) >= count,
              "caption_positions": positions}
    base = np.linspace(1.0, 1.0 / steps, steps)
    sigmas = np.append(3 * base / (1 + 2 * base), 0.0).astype(np.float32)
    latents = np.random.default_rng(seed).standard_normal((16, h, h), dtype=np.float32)
    denoiser = session(directory, "denoiser", device)
    for sigma, following in zip(sigmas[:-1], sigmas[1:], strict=True):
        patches = latents.reshape(16, h // 2, 2, h // 2, 2).transpose(1, 3, 2, 4, 0).reshape(1, -1, 64)
        inputs["image_tokens"] = np.ascontiguousarray(patches)
        inputs["timestep"] = np.array([1 - sigma], dtype=np.float32)
        velocity = denoiser.run(["velocity"], inputs)[0]
        if not np.isfinite(velocity).all():
            raise ValueError("Non-finite Z-Image denoising prediction")
        delta = velocity.reshape(h // 2, h // 2, 2, 2, 16).transpose(4, 0, 2, 1, 3).reshape(16, h, h)
        latents += (following - sigma) * delta
    del denoiser
    decoder = session(directory, "decoder", device)
    pixels = decoder.run(["pixels"], {"latents": latents[None]})[0][0]
    if pixels.shape != (3, size, size) or not np.isfinite(pixels).all():
        raise ValueError("Invalid Z-Image decoder output")
    return ids, caption, latents, pixels


def probes(array, count):
    import numpy as np

    flat = np.asarray(array, dtype=np.float32).ravel()
    return flat[np.linspace(0, len(flat) - 1, count, dtype=np.int64)]


def build(source, output):
    import numpy as np

    shutil.copytree(source / "converted", output / "converted")
    shutil.copyfile(source / "README.md", output / "source-model-card.md")
    expected = json.loads(Path(__file__).with_name("zimage_reference.json").read_text())
    ids, caption, latents, image = sample(output / "converted", PROBE_PROMPT, 947, 128, 1, "cpu")
    if ids != expected["ids"]:
        raise ValueError("Z-Image token IDs differ from the ranked checkpoint reference")
    metrics = {}
    for key, actual in (("caption", caption), ("one_step_latent", latents), ("pixels", image)):
        reference = np.array(expected[key], dtype=np.float32)
        selected = probes(actual, len(reference))
        error = float(np.linalg.norm(selected - reference) / np.linalg.norm(reference))
        if not np.isfinite(error) or error > expected["max_relative_l2"][key]:
            raise ValueError(f"Z-Image {key} differs from the ranked native reference ({error:.4f})")
        metrics[key] = error
    return {"reference_source": REPOSITORY, "revision": REVISION, "reference_weights": expected["ranked_weights"],
            "token_ids": ids, "cpu_probe": {"resolution": 128, "steps": 1, "relative_l2": metrics}}


def checked_bundle(directory):
    root = Path(directory).resolve(strict=True)
    receipt = json.loads((root / "build-receipt.json").read_text())
    if (receipt.get("repository"), receipt.get("revision"), receipt.get("method")) != (REPOSITORY, REVISION, METHOD):
        raise ValueError("Expected the qualified ranked Z-Image build")
    manifest = json.loads(Path(__file__).with_name("ranked_builds.json").read_text())
    row = next(r for r in manifest["models"] if (r["repository"], r["revision"]) == (REPOSITORY, REVISION))
    companion, = row["build"]["companion_sources"]
    if (companion["repository"], companion["revision"]) != (COMPANION, COMPANION_REVISION):
        raise ValueError("Unrecognized Z-Image graph source")
    graphs = root / companion["prefix"]
    for name, size, digest in companion["files"]:
        path = (graphs / name).resolve(strict=True)
        if not path.is_relative_to(root) or path.stat().st_size != size:
            raise ValueError("Missing or unsafe Z-Image graph asset " + name)
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("Z-Image graph asset failed its pinned checksum: " + name)
    return graphs


def generate(directory, output, prompt, seed):
    import numpy as np
    import onnxruntime as ort
    from PIL import Image

    output = Path(output)
    if not output.parent.is_dir() or os.path.lexists(output):
        raise ValueError("Choose an unused PNG filename in an existing directory")
    if not 0 <= seed < 2**64:
        raise ValueError("Use a nonnegative 64-bit seed")
    directory = checked_bundle(directory)
    ort.preload_dlls()
    _, _, _, pixels = sample(directory, prompt, seed, 768, 9, "cuda")
    rgb = Image.fromarray(np.rint(np.clip(pixels, 0.0, 1.0).transpose(1, 2, 0) * 255).astype(np.uint8))
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        png = Path(tmp) / "image.png"
        rgb.save(png)
        os.link(png, output)
    return {"output": str(output), "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "seed": seed, "size": [768, 768], "steps": 9, "provider": "CUDAExecutionProvider"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=947)
    args = parser.parse_args(argv)
    print(json.dumps(generate(args.bundle, args.output, args.prompt, args.seed), indent=2))


if __name__ == "__main__":
    main()

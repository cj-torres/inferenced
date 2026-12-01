"""Render a 32 × 32 RGBA icon with local Nyx Image 36M and SigLIP ONNX graphs."""

import argparse
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from tokenizers import Tokenizer


def encode_prompt(text_encoder, tokenizer_path, prompt):
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.enable_padding(length=64, pad_id=1, pad_token="</s>")
    tokenizer.enable_truncation(max_length=64)
    prompt = prompt.strip()
    if not prompt.lower().startswith("pixel art icon of ") and " style pixel art icon of " not in prompt.lower():
        prompt = "pixel art icon of a " + prompt

    features = []
    for encoding in tokenizer.encode_batch([prompt, ""]):
        ids = np.asarray([encoding.ids], dtype=np.int64)
        # This SigLIP revision takes input IDs only by default. The full padded sequence is visible.
        feeds = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
        windows = []
        for start in range(0, 32, 8):
            feeds["token_indices"] = np.arange(start, start + 8, dtype=np.int64)
            pool, tokens = text_encoder.run(["pool", "tokens"], feeds)
            windows.append(tokens)
        features.append((pool, np.concatenate(windows, axis=1)))
    return features


def render(velocity, features, seed, steps, guidance):
    input_types = {value.name: value.type for value in velocity.get_inputs()}
    token_types = input_types["text_tokens"], input_types["text_mask"]
    prepared = []
    for pool, tokens in features:
        mask = np.ones((1, 32), dtype=np.bool_)
        if token_types == ("tensor(int64)", "tensor(int64)"):
            # The inferenced raw-tensor adapter decodes fixed-point features in its graph.
            tokens = np.rint(tokens * 8192).astype(np.int64)
            mask = mask.astype(np.int64)
        elif token_types != ("tensor(float)", "tensor(bool)"):
            raise ValueError(f"Unsupported Nyx conditioning input types {token_types}")
        prepared.append({"text_pool": pool, "text_tokens": tokens, "text_mask": mask})

    def predict(image, time):
        feeds = {"x": image, "t": np.asarray([time], dtype=np.float32)}
        conditioned = velocity.run(["v_pred"], {**feeds, **prepared[0]})[0]
        if time > 0.75 or guidance == 1:
            return conditioned
        empty = velocity.run(["v_pred"], {**feeds, **prepared[1]})[0]
        return empty + np.float32(guidance) * (conditioned - empty)

    pixels = np.random.default_rng(seed).standard_normal((1, 4, 32, 32), dtype=np.float32)
    schedule = np.linspace(1, 0, steps + 1)
    for current, following in zip(schedule[:-1], schedule[1:]):
        step = np.float32(following - current)
        first = predict(pixels, current)
        predicted = pixels + step * first
        if following == 0:
            pixels = predicted
        else:
            pixels += (step / np.float32(2)) * (first + predict(predicted, following))

    if not np.isfinite(pixels).all():
        raise ValueError("Nyx returned non-finite pixels")
    rgba = (pixels[0].transpose(1, 2, 0).clip(-1, 1) + 1) * 127.5
    rgba[:, :, 3] = np.where(rgba[:, :, 3] >= 128, 255, 0)
    rgba[rgba[:, :, 3] == 0] = 0
    return Image.fromarray(np.rint(rgba).astype(np.uint8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--text-encoder", type=Path, required=True, help="Windowed SigLIP graph from export_nyx_text.py")
    parser.add_argument("--velocity", type=Path, required=True, help="Published Nyx graph or inferenced velocity bundle graph")
    parser.add_argument("--tokenizer", type=Path, required=True, help="SigLIP tokenizer.json")
    parser.add_argument("--output", type=Path, required=True, help="Destination PNG")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance", type=float, default=4.0)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if not args.prompt.strip() or args.seed < 0 or min(args.steps, args.threads) < 1 or not math.isfinite(args.guidance):
        parser.error("Supply a prompt, a nonnegative seed, positive steps and threads, and finite guidance")

    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    providers = ["CPUExecutionProvider"]
    encoder = ort.InferenceSession(str(args.text_encoder), options, providers=providers)
    features = encode_prompt(encoder, args.tokenizer, args.prompt)
    del encoder
    velocity = ort.InferenceSession(str(args.velocity), options, providers=providers)
    render(velocity, features, args.seed, args.steps, args.guidance).save(args.output, format="PNG")


if __name__ == "__main__":
    main()

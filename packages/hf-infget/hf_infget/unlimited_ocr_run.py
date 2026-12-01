"""Single global-view Unlimited-OCR inference with the published CPU ONNX kernels."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
from tokenizers import Tokenizer


def pixels(image):
    page = ImageOps.pad(ImageOps.exif_transpose(image).convert("RGB"), (1024, 1024),
                        color=(127, 127, 127))
    rgb = np.asarray(page, dtype=np.float32) / 255
    return np.ascontiguousarray(((rgb - 0.5) / 0.5).transpose(2, 0, 1)[None])


def session(path, threads):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class Reader:
    def __init__(self, directory, threads=4):
        self.sessions = {name: session(directory / (name + ".onnx"), threads)
                         for name in ("vision", "attention", "ffn", "router", "combine", "head")}
        index = json.loads((directory / "weights.json").read_text())
        # A single mapping lets the OS evict cold experts between requests.
        values = np.memmap(directory / "decoder.f32", dtype="<f4", mode="r")
        self.weights = {key: np.ndarray(tuple(shape), dtype="<f4", buffer=values, offset=offset)
                        for key, (offset, shape) in index.items()}
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))

    def ffn(self, hidden, prefix):
        return self.sessions["ffn"].run(None, {
            "x": hidden,
            **{name: self.weights[prefix + "." + name + "_proj.weight"]
               for name in ("gate", "up", "down")},
        })[0]

    def decode(self, visual, max_tokens=64):
        if not 1 <= max_tokens <= 128:
            raise ValueError("max_tokens must be between 1 and 128")
        weights = self.weights
        embeddings = weights["model.embed_tokens.weight"]
        newline = np.broadcast_to(weights["model.image_newline"], (16, 1, 1280))
        grid = np.concatenate((visual.reshape(16, 16, 1280), newline), axis=1)
        prompt = self.tokenizer.encode("document parsing.", add_special_tokens=False).ids
        x = np.concatenate((embeddings[[0]], grid.reshape(272, 1280),
                            weights["model.view_seperator"][None], embeddings[prompt]))
        empty = np.empty((10, 0, 128), dtype=np.float32)
        caches = [(empty, empty)] * 12
        position = 0
        tokens = []
        for _ in range(max_tokens):
            length = x.shape[0]
            positions = np.arange(position, position + length, dtype=np.float32)
            frequencies = positions[:, None] * (1.0 / (10000 ** (np.arange(0, 128, 2, dtype=np.float32) / 128)))
            angles = np.concatenate((frequencies, frequencies), axis=-1)
            mask = np.where(np.arange(position + length)[None] > positions[:, None],
                            np.finfo(np.float32).min, 0).astype(np.float32)
            for i, (prior_k, prior_v) in enumerate(caches):
                prefix = f"model.layers.{i}."
                params = {a: weights[prefix + "self_attn." + a + "_proj.weight"]
                          for a in ("q", "k", "v", "o")}
                residual, normalized, key, value = self.sessions["attention"].run(None, {
                    **params, "x": x, "input_norm": weights[prefix + "input_layernorm.weight"],
                    "post_norm": weights[prefix + "post_attention_layernorm.weight"],
                    "cos": np.cos(angles), "sin": np.sin(angles), "mask": mask,
                    "prior_k": prior_k, "prior_v": prior_v})
                caches[i] = (key, value)
                mlp = prefix + "mlp"
                if i == 0:
                    x = residual + self.ffn(normalized, mlp)
                    continue
                scores, selected = self.sessions["router"].run(None, {
                    "x": normalized, "gate": weights[mlp + ".gate.weight"]})
                # Gather only selected rows. Each expert runs once for the
                # minibatch; scatter its outputs back to their original slots.
                routed = np.empty((length, 6, 1280), dtype=np.float32)
                for expert in np.unique(selected):
                    rows, slots = np.nonzero(selected == expert)
                    routed[rows, slots] = self.ffn(normalized[rows], mlp + f".experts.{expert}")
                x = self.sessions["combine"].run(None, {
                    "routed": routed, "scores": scores, "shared": self.ffn(normalized, mlp + ".shared_experts"),
                    "residual": residual})[0]
            logits = self.sessions["head"].run(None, {"x": x[-1:], "norm": weights["model.norm.weight"],
                                                        "head": weights["lm_head.weight"]})[0]
            next_id = int(logits.argmax())
            tokens.append(next_id)
            if next_id == 1:
                break
            position += length
            x = embeddings[[next_id]]
        finished = tokens[-1] == 1
        markup = self.tokenizer.decode(tokens[:-1] if finished else tokens, skip_special_tokens=False)
        # Preserve every generated layout token in markup. The plain text view
        # drops paired reference labels and detector boxes, including a partial
        # metadata segment if the caller reached its token limit.
        text = re.sub(r"<\|(det|ref)\|>.*?(?:<\|/\1\|>|$)", "", markup, flags=re.DOTALL)
        return {"text": text, "markup": markup, "token_ids": tokens, "finish": "eos" if finished else "length"}

    def read(self, image, max_tokens=64):
        visual = self.sessions["vision"].run(None, {"pixel_values": pixels(image)})[0]
        return self.decode(visual, max_tokens)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    reader = Reader(Path(__file__).resolve().parent, args.threads)
    with Image.open(args.image) as image:
        print(json.dumps(reader.read(image, args.max_tokens), ensure_ascii=False))

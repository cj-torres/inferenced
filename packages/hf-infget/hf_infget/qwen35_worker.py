"""Qualify and run the reviewed Qwen3.5-2B hybrid INT4 text decoder on CPU."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import shutil

PROMPTS = (
    "Answer with one word. What is the capital of France?",
    "Answer with only the integer. What is 7 times 8?",
    "Write a short sentence about the planet Mars.",
    "What comes next? red, green, blue, red, green,",
)
GRAPH_NAMES = ("embed_tokens_q4.onnx", "decoder_model_merged_q4.onnx")


def render(prompt):
    # Single plain-text user message with thinking disabled in the source template.
    return "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class TextDecoder:
    def __init__(self, directory):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.stop_ids = {self.tokenizer.token_to_id(marker) for marker in ("<|im_end|>", "<|endoftext|>")}
        if None in self.stop_ids:
            raise ValueError("Qwen stop tokens missing from tokenizer")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        options.inter_op_num_threads = 1
        self.embedding, self.decoder = [
            ort.InferenceSession(str(directory / "onnx" / name), options, providers=["CPUExecutionProvider"])
            for name in GRAPH_NAMES
        ]
        self.cache_shapes = {}
        for item in self.decoder.get_inputs():
            if item.name.startswith("past_"):
                self.cache_shapes[item.name] = tuple(
                    value if isinstance(value, int) else {"batch_size": 1, "past_sequence_length": 0}[value]
                    for value in item.shape
                )
        self.cache_names = [item.name.replace("present.", "past_key_values.").replace("present_", "past_")
                            for item in self.decoder.get_outputs()[1:]]
        if set(self.cache_names) != set(self.cache_shapes) or not self.cache_names:
            raise ValueError("The hybrid decoder has an unexpected cache interface")

    def generate(self, prompt, max_new_tokens):
        import numpy as np

        ids = self.tokenizer.encode(render(prompt), add_special_tokens=False).ids
        if not 1 <= max_new_tokens <= 64 or len(ids) + max_new_tokens > 512:
            raise ValueError("Use 1–64 new tokens and at most 512 prompt plus generated tokens")
        feeds = {name: np.zeros(shape, np.float32) for name, shape in self.cache_shapes.items()}
        step = np.array([ids], dtype=np.int64)
        previous = 0
        result = []
        for _ in range(max_new_tokens):
            total = previous + step.shape[1]
            feeds["inputs_embeds"] = self.embedding.run(None, {"input_ids": step})[0]
            feeds["attention_mask"] = np.ones((1, total), dtype=np.int64)
            # The three axes of multimodal rotary positions coincide for plain text.
            feeds["position_ids"] = np.tile(np.arange(previous, total, dtype=np.int64), (3, 1, 1))
            feeds["num_logits_to_keep"] = np.array(1, dtype=np.int64)
            logits, *state = self.decoder.run(None, feeds)
            token = int(np.argmax(logits[0, -1]))
            result.append(token)
            if token in self.stop_ids:
                break
            feeds.update(zip(self.cache_names, state, strict=True))
            step = np.array([[token]], dtype=np.int64)
            previous = total
        return ids, result


def native_reference(source):
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    torch.set_num_threads(3)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
        source, dtype=torch.bfloat16, local_files_only=True, use_safetensors=True, output_loading_info=True,
    )
    if any(info[key] for key in ("missing_keys", "mismatched_keys", "unexpected_keys", "error_msgs")):
        raise ValueError(f"Native checkpoint weights did not load cleanly: {info}")
    model.eval()
    stop_ids = [tokenizer.eos_token_id, model.config.text_config.eos_token_id]
    rows = []
    for prompt in PROMPTS:
        rendered = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=False)
        if rendered != render(prompt):
            raise ValueError("Serving prompt format differs from the ranked checkpoint template")
        batch = tokenizer(rendered, add_special_tokens=False, return_tensors="pt")
        with torch.inference_mode():
            generated = model.generate(**batch, do_sample=False, max_new_tokens=6, eos_token_id=stop_ids,
                                       pad_token_id=tokenizer.pad_token_id)
        expected = generated[0, batch.input_ids.shape[1]:].tolist()
        rows.append({"prompt": prompt, "input_ids": batch.input_ids[0].tolist(), "expected_ids": expected,
                     "expected_text": tokenizer.decode(expected, skip_special_tokens=True)})
    return rows


def standardize_decoder(path):
    import onnx

    graph = onnx.load(path, load_external_data=False)
    standard, = [item for item in graph.opset_import if not item.domain]
    legacy = [node for node in graph.graph.node if not node.domain and node.op_type == "SimplifiedLayerNormalization"]
    if standard.version != 21 or len(legacy) != 13:
        raise ValueError("Unexpected graph revision for the Qwen3.5 RMS normalization rewrite")
    for node in legacy:
        if len(node.input) != 2 or len(node.output) != 1:
            raise ValueError("Unexpected RMS normalization inputs or outputs")
        node.op_type = "RMSNormalization"
    # The ranked companion uses ORT's legacy name in the default ONNX domain.
    # The standard one-output RMS operator accepts the same axis, epsilon and stash type.
    standard.version = 23
    onnx.save(graph, path)


def build(source, output):
    rows = native_reference(source)
    graph_dir = output / "onnx"
    graph_dir.mkdir()
    for name in GRAPH_NAMES:
        for filename in (name, name + "_data"):
            shutil.copyfile(source / "converted" / "onnx" / filename, graph_dir / filename)
    shutil.copyfile(source / "tokenizer.json", output / "tokenizer.json")
    standardize_decoder(graph_dir / "decoder_model_merged_q4.onnx")
    shutil.copyfile(__file__, output / "generate.py")
    decoder = TextDecoder(output)
    for i, row in enumerate(rows):
        prompt_ids, generated = decoder.generate(row["prompt"], 6)
        expected = row["expected_ids"]
        if row["input_ids"] != prompt_ids or generated[0] != expected[0]:
            raise ValueError(f"Qwen prompt IDs or first generated token differ for {row['prompt']!r}")
        if i < 2 and (generated != expected or generated[-1] not in decoder.stop_ids):
            raise ValueError(f"Closed-answer greedy decoding differs for {row['prompt']!r}")
        row["generated_ids"] = generated
        row["generated_text"] = decoder.tokenizer.decode(generated)
    return {"scope": "single-turn text generation with thinking disabled, greedy CPU INT4",
            "graph_rewrite": "13 legacy RMS normalizations to standard opset 23 RMSNormalization",
            "first_tokens_exact": len(rows), "closed_answers_exact": 2, "fixtures": rows,
            "versions": {name: version(name) for name in ("torch", "transformers", "onnxruntime", "tokenizers")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path(__file__).resolve().parent, help="Verified output directory for recipe 74")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()
    decoder = TextDecoder(args.directory)
    _, tokens = decoder.generate(args.prompt, args.max_new_tokens)
    print(json.dumps({"text": decoder.tokenizer.decode(tokens), "generated_ids": tokens}, ensure_ascii=False))


if __name__ == "__main__":
    main()

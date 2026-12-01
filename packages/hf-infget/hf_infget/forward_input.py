"""Turn text into a raw inference request using a built forward recipe."""
import hashlib
import json
from pathlib import Path

from inference_client import Fault


def text_request(directory, model, text, pair=None):
    try:
        from tokenizers import Tokenizer
    except ImportError as error:
        raise Fault("NEEDS_INPUT", "Install the hf-infget[text-input] extra to encode text") from error

    if any(len(value.encode("utf-8")) > 65536 for value in (text, pair) if value is not None):
        raise Fault("INPUT_LIMIT", "Each text value must fit within 64 KiB")
    root = Path(directory)
    try:
        recipe = json.loads((root / "input-recipe.json").read_text())
        contract = json.loads((root / "contract.json").read_text())
    except (OSError, ValueError) as error:
        raise Fault("NEEDS_INPUT", "Select a built forward recipe with a raw tensor contract") from error
    names = contract.get("inputs", {})
    if (recipe.get("type") != "fast-tokenizer" or recipe.get("tokenizer") != "tokenizer.json"
            or not names or set(names) - {"input_ids", "attention_mask", "token_type_ids"}
            or type(recipe.get("max_tokens")) is not int or not 1 <= recipe["max_tokens"] <= 32
            or recipe.get("truncation_side") not in ("left", "right")):
        raise Fault("NEEDS_ADAPTER", "The recipe does not describe supported text tensors")
    path = root / "tokenizer.json"
    try:
        if path.stat().st_size > 32 * 1024**2:
            raise Fault("INPUT_LIMIT", "Tokenizer exceeds the portable input limit")
        payload = path.read_bytes()
    except OSError as error:
        raise Fault("NEEDS_INPUT", "The built recipe's tokenizer is missing") from error
    if hashlib.sha256(payload).hexdigest() != recipe.get("tokenizer_sha256"):
        raise Fault("INTEGRITY_MISMATCH", "Tokenizer bytes differ from the tested input recipe")
    tokenizer = Tokenizer.from_str(payload.decode("utf-8"))
    tokenizer.no_padding()
    tokenizer.enable_truncation(max_length=recipe["max_tokens"], direction=recipe["truncation_side"])
    encoding = tokenizer.encode(text, pair)
    values = {"input_ids": encoding.ids, "attention_mask": encoding.attention_mask,
              "token_type_ids": encoding.type_ids}
    tensors = {name: {"dtype": "int64", "shape": [1, len(values[name])], "values": values[name]} for name in names}
    if not encoding.ids:
        raise Fault("NEEDS_INPUT", "No tokens were produced for this input")
    return {"model": model, "task": "tensor", "input": tensors}

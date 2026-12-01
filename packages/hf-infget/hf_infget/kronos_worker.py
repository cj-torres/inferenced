"""Build and qualify the standalone Kronos candle tokenizer's encode/decode graph."""
import json
import sys


def build(source, output):
    import numpy as np
    import onnxruntime as ort
    import torch
    from safetensors.torch import load_file

    sys.path.insert(0, str(source/"reference-code"))
    from model import KronosTokenizer

    config = json.loads((source/"config.json").read_text())
    model = KronosTokenizer(**config).eval()
    model.load_state_dict(load_file(str(source/"model.safetensors")), strict=True)
    torch.set_num_threads(2)

    class Codec(torch.nn.Module):
        def __init__(self, tokenizer):
            super().__init__()
            self.tokenizer = tokenizer

        def forward(self, candles):
            tokens = self.tokenizer.encode(candles)
            return tokens, self.tokenizer.decode(tokens)

    rng = np.random.default_rng(2026)
    fixtures = [np.zeros((1, 32, 6), dtype=np.float32)]
    fixtures += [rng.normal(size=(1,32,6)).astype(np.float32) * (0.2 + i / 5) for i in range(7)]
    path = output/"tokenizer.onnx"
    torch.onnx.export(Codec(model).eval(), (torch.from_numpy(fixtures[0]),), str(path), dynamo=False,
                      opset_version=18, input_names=["candles"], output_names=["tokens", "reconstruction"])
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    maximum = 0.0
    cases = []
    with torch.inference_mode():
        for values in fixtures:
            native_ids = model.encode(torch.from_numpy(values))
            native_reconstruction = model.decode(native_ids).numpy()
            ids, reconstructed = session.run(None, {"candles": values})
            if not np.array_equal(ids, native_ids.numpy()) or not np.allclose(reconstructed, native_reconstruction, atol=1e-4, rtol=0):
                raise ValueError("Kronos token IDs or reconstruction differ from the native checkpoint")
            maximum = max(maximum, float(np.abs(reconstructed-native_reconstruction).max()))
            cases.append({"inputs": {"candles": values.tolist()}, "outputs": {"tokens": native_ids.tolist(),
                                                                               "reconstruction": native_reconstruction.tolist()}})
    (output/"tokenizer-reference.json").write_text(json.dumps({"reference": "KronosTokenizer.encode/decode", "cases": cases}, allow_nan=False))
    return {"fixtures": len(fixtures), "maximum_absolute_error": maximum, "tokens_equal": True,
            "input": "32 normalized OHLC, volume and amount rows as float32 [1,32,6]",
            "outputs": "Hierarchical codebook IDs and reconstruction in input coordinates"}

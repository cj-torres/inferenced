"""Convert the two FP32 PulseVAD networks in the ranked audio.cpp collection."""
import json
import sys


def build(source, output):
    import numpy as np
    import torch
    import torch.nn.functional as functional
    import onnxruntime as ort
    from gguf import GGUFReader

    code = source / "reference-code"
    sys.path.insert(0, str(code))
    from pulsevad.frontend_np import extract_log_mel_np, get_mel_filterbank, _HANN_WINDOW
    from pulsevad.quantize import FoldedPulseVAD, fold_batchnorm
    from pulsevad.model import PulseVAD

    torch.set_num_threads(2)
    collection = source / "PulseVAD-GGUF"
    original, exported = [], []
    for size, checkpoint in (("2.1k", "pulsevad_2.1k.pth"), ("81k", "pulsevad_teacher_81k.pth")):
        reference = torch.load(code / "pulsevad/data" / checkpoint, map_location="cpu", weights_only=True)
        native = FoldedPulseVAD(reference["dims"]) if size == "2.1k" else PulseVAD()
        native.load_state_dict(reference["state_dict"], strict=True)
        original.append(native.eval())
        converted = FoldedPulseVAD(reference.get("dims") if size == "2.1k" else None)
        reader = GGUFReader(str(collection / f"pulsevad-{size}-f32.gguf"))
        state = {t.name.removeprefix("weights/"): torch.from_numpy(t.data.copy()) for t in reader.tensors}
        bank, window = state.pop("frontend.mel_filterbank"), state.pop("frontend.window")
        if not np.array_equal(bank.numpy(), get_mel_filterbank().T) or not np.array_equal(window.numpy(), _HANN_WINDOW):
            raise ValueError("GGUF frontend differs from the pinned native frontend")
        converted.load_state_dict(state, strict=True)
        folded = native if size == "2.1k" else fold_batchnorm(native)
        for name, tensor in folded.state_dict().items():
            torch.testing.assert_close(state[name], tensor, rtol=2e-6, atol=2e-6)
        exported.append(converted.eval())

    class VoiceActivity(torch.nn.Module):
        def __init__(self, networks):
            super().__init__()
            self.networks = torch.nn.ModuleList(networks)
            self.register_buffer("bank", bank.T.double())
            self.register_buffer("window", functional.pad(window, (56, 56)))
            angle = torch.arange(512, dtype=torch.float64)[:, None] * torch.arange(257, dtype=torch.float64)[None, :] * (2*np.pi/512)
            self.register_buffer("real", angle.cos())
            self.register_buffer("imag", angle.sin())

        def forward(self, waveform):
            emphasized = torch.cat((waveform[:, :1], waveform[:, 1:] - 0.97 * waveform[:, :-1]), 1)
            centered = emphasized - emphasized.mean(-1, keepdim=True)
            norm = centered / (centered.square().mean(-1, keepdim=True).sqrt() + 1e-5)
            padded = functional.pad(norm, (256, 256), mode="reflect")
            # The 200 ms frontend always has 21 frames. A fixed index tensor
            # keeps the gather exportable even when ONNX infers dynamic pad axes.
            indices = torch.arange(21)[:, None] * 160 + torch.arange(512)[None, :]
            framed = (padded[:, indices] * self.window).double()
            power = (framed @ self.real).square() + (framed @ self.imag).square()
            mel = ((power @ self.bank) + 1e-5).log().transpose(1, 2)
            centered_mel = mel - mel.mean(-1, keepdim=True)
            feats = (centered_mel / (centered_mel.square().mean(-1, keepdim=True).sqrt() + 1e-5)).float()
            return torch.stack([net(feats).softmax(-1)[:, 1] for net in self.networks], dim=1)

    graph = output / "pulsevad.onnx"
    rng = np.random.default_rng(28)
    t = np.arange(3200) / 16000
    signals = [np.zeros(3200)] + [0.15*np.sin(2*np.pi*(97+n*31)*t) + rng.normal(0, .014*n, 3200) for n in range(1,8)]
    signals = [s[None, :].astype(np.float32) for s in signals]
    torch.onnx.export(VoiceActivity(exported).eval(), torch.from_numpy(signals[0]), str(graph), opset_version=17,
                      input_names=["waveform"], output_names=["speech_probability"], dynamo=False)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(graph), opts, providers=["CPUExecutionProvider"])
    cases, errors = [], []
    for signal in signals:
        features = torch.from_numpy(extract_log_mel_np(signal))
        with torch.inference_mode():
            wanted = torch.stack([net(features).softmax(-1)[:,1] for net in original], dim=1).numpy()
        actual, = session.run(None, {"waveform": signal})
        np.testing.assert_allclose(actual, wanted, rtol=0, atol=1e-4)
        errors.append(float(np.abs(actual-wanted).max()))
        cases.append({"inputs": {"waveform": signal.tolist()}, "outputs": {"speech_probability": wanted.tolist()}})
    engine = "PulseVAD native FP32 student and unfused teacher with the NumPy reference frontend"
    (output / "pulse-reference.json").write_text(json.dumps({"reference": engine, "cases": cases}, allow_nan=False))
    return {"reference": engine, "fixtures": len(cases), "maximum_absolute_error": max(errors),
            "input": "one 200 ms mono 16 kHz waveform, float32 [1,3200]",
            "output": "speech probability for the 2.1k student and 81k teacher, in that order"}

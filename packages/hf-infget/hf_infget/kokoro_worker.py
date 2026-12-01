"""Export Kokoro's phoneme-to-waveform network using its reviewed upstream ONNX wrapper."""
import json
from pathlib import Path
import shutil
import sys


def build(source, output):
    import numpy as np
    import onnxruntime as ort
    import torch

    sys.path.insert(0, str(source / "reference-code"))
    from kokoro.model import KModel, KModelForONNX

    torch.set_num_threads(2)
    config = json.loads((source / "config.json").read_text())
    options = {"repo_id": "hexgrad/Kokoro-82M", "config": config, "model": str(source / "kokoro-v1_0.pth")}
    torch.manual_seed(19)
    model = KModelForONNX(KModel(**options, disable_complex=True).eval()).eval()
    native = KModel(**options).eval()
    original_parameters = dict(native.named_parameters())
    for name, tensor in model.kmodel.named_parameters():
        if not torch.equal(original_parameters[name], tensor):
            raise ValueError("Upstream checkpoint did not bind identical weights for " + name)
    voice = torch.load(source / "voices/af_heart.pt", map_location="cpu", weights_only=True)
    np.save(output / "af_heart.npy", voice.numpy(), allow_pickle=False)
    shutil.copyfile(source / "config.json", output / "config.json")

    def inputs(phonemes, rate):
        ids = [config["vocab"][s] for s in phonemes]
        return torch.tensor([[0, *ids, 0]]), voice[len(ids)-1].reshape(1,256), torch.tensor([rate])

    examples = [("həlˈoʊ", 1.0), ("wˈɜːld", 1.15), ("tˈɛst", 0.9), ("wˌʌn tˈuː", 1.0)]
    graph = output / "kokoro.onnx"
    torch.onnx.export(model, inputs(*examples[0]), str(graph), opset_version=17, dynamo=False,
                      input_names=["input_ids", "style", "speed"], output_names=["waveform", "duration"],
                      dynamic_axes={"input_ids": {1: "tokens"}, "duration": {0: "tokens"}, "waveform": {0: "samples"}})
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(graph), opts, providers=["CPUExecutionProvider"])
    checks = []
    for text, speed in examples:
        args = inputs(text, speed)
        with torch.inference_mode():
            waveform, duration = native.forward_with_tokens(*args)
        feeds = {key: v.numpy() for key, v in zip(("input_ids", "style", "speed"), args, strict=True)}
        signal, lengths = session.run(None, feeds)
        reference = waveform.numpy().ravel()
        signal = signal.ravel()
        if not np.array_equal(lengths.ravel(), duration.numpy().ravel()) or signal.shape != reference.shape:
            raise ValueError("Kokoro token durations or audio length differ from the source model")
        # The vocoder draws noise and phase from each runtime's own generator.
        # Compare loudness and the spectral envelope along the utterance.
        def features(audio):
            windows = np.lib.stride_tricks.sliding_window_view(audio, 512)[::128]
            power = np.abs(np.fft.rfft(windows * np.hanning(512), axis=-1)) ** 2
            frequencies = np.fft.rfftfreq(512, 1/24000)
            mel = 2595 * np.log10(1 + frequencies / 700)
            edges = np.linspace(0, mel[-1], 42)
            filters = np.maximum(0, np.minimum((mel[:, None] - edges[:-2]) / np.diff(edges)[:-1],
                                                (edges[2:] - mel[:, None]) / np.diff(edges)[1:]))
            return np.sqrt(power @ filters)
        target, observed = features(reference), features(signal)
        cosine = float(np.sum(target * observed) / (np.linalg.norm(target) * np.linalg.norm(observed)))
        rms_ratio = float(np.linalg.norm(signal) / np.linalg.norm(reference))
        if not np.isfinite(signal).all() or not 0.85 <= rms_ratio <= 1.15 or not cosine >= 0.9:
            raise ValueError(f"Kokoro signal check failed with spectral cosine {cosine} and RMS ratio {rms_ratio}")
        checks.append({"phonemes": text, "speed": speed, "samples": int(signal.size), "mel_envelope_cosine": cosine,
                       "rms_ratio": rms_ratio, "exact_token_durations": True})
    return {"reference": "hexgrad Kokoro native complex STFT, af_heart voice", "sample_rate_hz": 24000,
            "input": "phoneme IDs from config.json, length-indexed style in af_heart.npy and positive speed",
            "scope": "phoneme-to-waveform, single utterance; stochastic vocoder", "fixtures": checks}

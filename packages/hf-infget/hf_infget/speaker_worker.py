"""Export and qualify the pinned 16 kHz mono WeSpeaker encoder."""
import json
import sys


def build(source, output):
    import numpy as np
    import onnxruntime as ort
    import torch
    from torchaudio.compliance import kaldi

    sys.path.insert(0, str(source/"reference-code"))
    from pyannote.audio.models.embedding.wespeaker.resnet import ResNet34

    # These three Lightning training metadata types are inert for inference.
    class Metadata:
        def __init__(self, *args):
            pass

    globals_ = [(Metadata, "pyannote.audio.core.task." + k) for k in ("Resolution", "Problem", "Specifications")]
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion, *globals_]):
        checkpoint = torch.load(source/"pytorch_model.bin", map_location="cpu", weights_only=True)
    encoder = ResNet34(80, 256, pooling_func="TSTP", two_emb_layer=False).eval()
    checkpoint_weights = checkpoint["state_dict"]
    if not all(k.startswith("resnet.") for k in checkpoint_weights):
        raise ValueError("Unexpected speaker checkpoint parameter")
    encoder.load_state_dict({k.removeprefix("resnet."): v for k,v in checkpoint_weights.items()}, strict=True)
    torch.set_num_threads(2)

    class WaveformEncoder(torch.nn.Module):
        def __init__(self, network):
            super().__init__()
            self.network = network
            # Fixed 25 ms Kaldi windows and an equivalent real-valued 512-point Fourier transform.
            angle = (torch.arange(400,dtype=torch.float64)[:,None] * torch.arange(257,dtype=torch.float64)[None,:]) * (2 * np.pi / 512)
            self.register_buffer("real", torch.cos(angle))
            self.register_buffer("imag", torch.sin(angle))
            self.register_buffer("window", torch.hamming_window(400, periodic=False))
            bank, _ = kaldi.get_mel_banks(80, 512, 16000., 20., 0., 100., -500., 1.)
            self.register_buffer("mel", torch.nn.functional.pad(bank,(0,1)).T.contiguous())

        def forward(self, waveform):
            framed = waveform.float().unfold(1, 400, 160)
            centered = framed - framed.mean(-1,keepdim=True)
            previous = torch.cat((centered[:,:,:1],centered[:,:,:-1]),-1)
            windowed = ((centered - 0.97*previous) * self.window).double()
            power = ((windowed @ self.real).square() + (windowed @ self.imag).square()).float()
            logmel = (power @ self.mel).clamp_min(torch.finfo(torch.float32).eps).log()
            return self.network(logmel-logmel.mean(1,keepdim=True))[1]

    options = dict(num_mel_bins=80, frame_length=25., frame_shift=10., sample_frequency=16000.,
                   dither=0., window_type="hamming", use_energy=False)
    rng = np.random.default_rng(62)
    t = np.arange(16000)/16000
    signals = [np.zeros(16000)]
    for n in range(1,8):
        signals.append(0.25*np.sin((100+73*n)*2*np.pi*t) + rng.normal(0, 0.015*n, 16000))
    signals = [np.rint(np.clip(s[None,:], -1, 32767/32768) * 32768).astype(np.int64) for s in signals]
    wrapper = WaveformEncoder(encoder).eval()
    graph = output/"speaker.onnx"
    torch.onnx.export(wrapper, (torch.from_numpy(signals[0]),), str(graph), dynamo=False, opset_version=17,
                      input_names=["waveform"], output_names=["embedding"], external_data=False)
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 2
    session = ort.InferenceSession(str(graph), settings, providers=["CPUExecutionProvider"])
    cases, errors = [], []
    with torch.inference_mode():
        for signal in signals:
            features = kaldi.fbank(torch.from_numpy(signal).float(), **options)
            baseline = encoder((features-features.mean(0)).unsqueeze(0))[1].numpy()
            actual, = session.run(None, {"waveform": signal})
            error = float(np.abs(actual-baseline).max())
            if actual.shape != (1,256) or not np.isfinite(actual).all() or error > 1e-4:
                raise ValueError(f"Speaker embedding disagrees with native Kaldi/ResNet reference: {error}")
            errors.append(error)
            cases.append({"inputs": {"waveform": signal.tolist()}, "outputs": {"embedding": baseline.tolist()}})
    engine = "torchaudio.compliance.kaldi.fbank + pyannote.audio WeSpeaker ResNet34"
    (output/"speaker-reference.json").write_text(json.dumps({"reference": engine, "cases": cases}, allow_nan=False))
    return {"reference": engine, "maximum_absolute_error": max(errors), "fixtures": len(cases),
            "input": "one second of signed 16-bit mono PCM samples at 16 kHz, carried as int64 [1,16000]", "output": "256 raw speaker embedding coordinates"}

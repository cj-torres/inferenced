"""Export and compare the OmniVoice acoustic LM and HiggsAudio codec on CPU."""
import gc
import shutil
from unittest.mock import patch


def build(source, dest):
    import numpy as np
    import onnxruntime as ort
    import torch
    from omnivoice import OmniVoice
    from transformers import HiggsAudioV2TokenizerModel

    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(84)
    sessions = ort.SessionOptions()
    sessions.intra_op_num_threads = 2
    sessions.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    summary = {}

    def compare(name, module, names, output, cases, native, tolerance):
        folder = dest / name
        folder.mkdir()
        graph = folder / "model.onnx"
        with torch.inference_mode():
            references = [native(*args).detach().numpy().copy() for args in cases]
            torch.onnx.export(module.eval(), cases[0], str(graph), input_names=names, output_names=[output],
                              opset_version=18, dynamo=False, do_constant_folding=False)
        session = ort.InferenceSession(str(graph), sessions, providers=["CPUExecutionProvider"])
        errors = []
        agreement = []
        waveform_cosines = []
        qualified = True
        for args, reference in zip(cases, references, strict=True):
            actual, = session.run(None, {k:v.numpy() for k,v in zip(names, args, strict=True)})
            if np.issubdtype(reference.dtype, np.integer):
                if actual.shape != reference.shape or not np.array_equal(actual[:,0], reference[:,0]):
                    raise ValueError("OmniVoice semantic codec IDs differ from the native encoder")
                agreement.append(float(np.mean(actual == reference)))
                # Residual codebooks select nearest neighbours. Check whether any
                # boundary crossings affect the reconstructed signal as well.
                with torch.inference_mode():
                    a = module.codec.decode(torch.from_numpy(actual)).audio_values.flatten()
                    b = module.codec.decode(torch.from_numpy(reference)).audio_values.flatten()
                    cosine = float(torch.nn.functional.cosine_similarity(a, b, dim=0))
                waveform_cosines.append(cosine)
                if agreement[-1] != 1:
                    qualified = False
            else:
                np.testing.assert_allclose(actual, reference, atol=tolerance, rtol=0)
            if name == "acoustic_lm":
                agreement.append(float(np.mean(actual.argmax(-1) == reference.argmax(-1))))
                if agreement[-1] < .999:
                    raise ValueError("Audio codebook predictions diverged from native OmniVoice")
            if not np.issubdtype(reference.dtype, np.integer):
                errors.append(float(np.abs(reference-actual).max()))
        summary[name] = {"fixtures": len(cases), "native_parity": qualified}
        if not qualified:
            # Keep the differing outputs in the receipt. Publish only the two
            # synthesis stages that can independently pass native comparisons.
            shutil.rmtree(folder)
        if errors:
            summary[name]["maximum_absolute_error"] = max(errors)
        if waveform_cosines:
            summary[name]["minimum_reconstruction_cosine"] = min(waveform_cosines)
        if agreement:
            summary[name]["minimum_code_agreement"] = min(agreement)

    class Encoder(torch.nn.Module):
        def __init__(self, codec):
            super().__init__()
            self.codec = codec

        def forward(self, audio):
            return self.codec.encode(audio).audio_codes

    class Decoder(torch.nn.Module):
        def __init__(self, codec):
            super().__init__()
            self.codec = codec

        def forward(self, codes):
            return self.codec.decode(codes).audio_values

    codec = HiggsAudioV2TokenizerModel.from_pretrained(source / "audio_tokenizer", local_files_only=True,
            dtype=torch.float32, attn_implementation="eager", use_safetensors=True).eval()
    waveforms = [(torch.randn((1,1,24000),generator=generator)*scale,) for scale in (.08, .16, .3)]
    with torch.inference_mode():
        codes = [(codec.encode(audio).audio_codes,) for audio, in waveforms]
    from transformers.models.hubert import modeling_hubert
    native_mask = modeling_hubert.create_bidirectional_mask
    def full_window_mask(*args, **kwargs):
        if kwargs.get("attention_mask") is None and torch.jit.is_tracing():
            # All 24,000 samples are present. Eager attention without a bias
            # then attends to the complete clip, as the native model does.
            return None
        return native_mask(*args, **kwargs)
    with patch.object(modeling_hubert, "create_bidirectional_mask", full_window_mask):
        compare("codec_encoder", Encoder(codec), ["waveform"], "audio_codes", waveforms, Encoder(codec), 0)
    compare("codec_decoder", Decoder(codec), ["audio_codes"], "waveform", codes, Decoder(codec), 2e-4)
    del codec, codes, waveforms
    gc.collect()

    class AcousticLM(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, ids, audio_mask, attention, positions):
            # The model normally constructs this additive mask internally.
            # Passing it explicitly also supports block attention at inference.
            bias = torch.zeros_like(attention, dtype=torch.float32).masked_fill(~attention, torch.finfo(torch.float32).min)
            return self.model(input_ids=ids, audio_mask=audio_mask, attention_mask={"full_attention": bias},
                              position_ids=positions).logits

    model = OmniVoice.from_pretrained(str(source), train=True, local_files_only=True, dtype=torch.float32,
                                       attn_implementation="eager", use_safetensors=True).eval()
    cases = []
    for text_length in (8, 16, 24):
        sequence = 64
        ids = torch.randint(0, 1024, (1, 8, sequence), generator=generator)
        ids[:, :, :text_length] = torch.randint(1025, 55000, (1, 1, text_length), generator=generator)
        audio_mask = torch.arange(sequence)[None, :] >= text_length
        attention = torch.ones((1, 1, sequence, sequence), dtype=torch.bool)
        attention[:,:,:text_length,text_length:] = False
        cases.append((ids, audio_mask, attention, torch.arange(sequence)[None, :]))

    def native(ids, audio_mask, attention, positions):
        # OmniVoice normally passes a boolean block mask to native SDPA.
        # Eager attention in Transformers adds floating-point score biases.
        model.llm.set_attn_implementation("sdpa")
        try:
            return model(input_ids=ids, audio_mask=audio_mask, attention_mask=attention, position_ids=positions).logits
        finally:
            model.llm.set_attn_implementation("eager")

    compare("acoustic_lm", AcousticLM(model), ["input_ids","audio_mask","attention_mask","position_ids"],
            "logits", cases, native, 5e-3)
    for name in ("tokenizer.json","tokenizer_config.json","config.json"):
        shutil.copyfile(source/name,dest/name)
    from transformers import AutoTokenizer
    from omnivoice.models.omnivoice import GenerationTask, OmniVoiceGenerationConfig
    import importlib.util
    spec = importlib.util.spec_from_file_location("omnivoice_sample", "/sampler.py")
    sampler = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sampler)
    model.text_tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    model.llm.set_attn_implementation("sdpa")
    config = OmniVoiceGenerationConfig(num_step=8, t_shift=1.0, guidance_scale=0.0,
                                      position_temperature=0.0, class_temperature=0.0)
    programs = []
    for text in ("Hello.", "Thank you."):
        task = GenerationTask(1, [text], [25], ["en"], [None], [None], [None], [None])
        with torch.inference_mode():
            expected, = model._generate_iterative(task, config)
        result, signal = sampler.synthesize(dest, text)
        np.testing.assert_array_equal(result, expected.numpy())
        if signal.shape != (24000,) or not np.isfinite(signal).all() or np.std(signal) < .001:
            raise ValueError("Unexpected generated speech signal")
        programs.append({"text": text, "code_ids_exact": int(result.size), "samples": int(signal.size)})
    return {"public_synthesis": programs, "reference":"OmniVoice 0.2.1 and Transformers HiggsAudioV2TokenizerModel", "networks":summary,
            "scope":"one-second 24 kHz plain-English speech, 64-position acoustic LM and codec decoder"}

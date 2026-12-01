"""Export and compare bounded single-forward Transformers recipes in an offline worker."""
import gc
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

OUTPUTS = {
    "sequence-classification": ("logits",),
    "token-classification": ("logits",),
    "extractive-qa": ("start_logits", "end_logits"),
    "text-encoder": ("last_hidden_state",),
    "image-classification": ("logits",),
    "ctc-logits": ("logits",),
}
TEXT_CASES = [
    ("The museum opens at ten.", None),
    ("A surprising improvement over yesterday's result.", None),
    ("¿Dónde está la estación?", None),
    ("東京で電車に乗ります。", None),
    ("The train stopped beside the river. " * 12, None),
    ("When is the concert?", "The concert begins on Tuesday evening."),
    ("A blue bird", "A bird perched on a red fence."),
    ("Which station?", "The next train stops at North Station. " * 10),
]
TOLERANCE = 1e-3


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def tensor(array):
    return {"dtype": str(array.dtype), "shape": list(array.shape), "values": array.reshape(-1).tolist()}


def text_examples(source, output, config):
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("The text recipe requires a portable fast tokenizer")
    maximum = min(32, tokenizer.model_max_length, getattr(config, "max_position_embeddings", 32))
    if maximum < 8:
        raise ValueError("The checkpoint has no usable 8-token test context")
    frozen = output / "tokenizer.json"
    tokenizer.backend_tokenizer.save(str(frozen))
    portable = Tokenizer.from_file(str(frozen))
    portable.no_padding()
    portable.enable_truncation(max_length=maximum, direction=tokenizer.truncation_side)
    cases = []
    for index, (text, pair) in enumerate(TEXT_CASES):
        padded = index == 0
        if padded:
            portable.enable_padding(length=maximum, direction=tokenizer.padding_side,
                                    pad_id=tokenizer.pad_token_id, pad_token=tokenizer.pad_token)
        reference = tokenizer(text, text_pair=pair, truncation=True, max_length=maximum,
                              padding="max_length" if padded else False, return_tensors="pt")
        encoding = portable.encode(text, pair)
        portable.no_padding()
        expected = {"input_ids": encoding.ids, "attention_mask": encoding.attention_mask,
                    "token_type_ids": encoding.type_ids}
        for name, array in reference.items():
            if name in expected and array.tolist() != [expected[name]]:
                raise ValueError("Portable tokenizer differs from native " + name)
        cases.append(dict(reference))
    recipe = {"type": "fast-tokenizer", "tokenizer": "tokenizer.json",
              "tokenizer_sha256": hashlib.sha256(frozen.read_bytes()).hexdigest(),
              "max_tokens": maximum, "truncation_side": tokenizer.truncation_side,
              "tokenizer_cases": len(cases)}
    return cases, recipe


def image_examples(source):
    from PIL import Image
    import numpy as np
    from transformers import AutoImageProcessor

    processor = AutoImageProcessor.from_pretrained(source, local_files_only=True, trust_remote_code=False, use_fast=False)
    cases = []
    for index in range(8):
        rows, cols = np.indices((80 + index * 8, 96 + index * 5))
        pixels = np.stack(((cols * (index + 1)) % 256, (rows * 3) % 256, (rows + cols * 2) % 256), axis=-1)
        cases.append(dict(processor(images=Image.fromarray(pixels.astype("uint8")), return_tensors="pt")))
    recipe = {"type": "image-processor", "processor": "preprocessor_config.json",
              "rgb": True, "processor_class": type(processor).__name__}
    return cases, recipe


def audio_examples(source):
    import numpy as np
    from transformers import AutoFeatureExtractor

    extractor = AutoFeatureExtractor.from_pretrained(source, local_files_only=True, trust_remote_code=False)
    rate = extractor.sampling_rate
    if rate != 16000:
        raise ValueError("This CTC recipe requires a 16 kHz feature extractor")
    time = np.arange(8000, dtype=np.float32) / rate
    cases = []
    for index in range(8):
        waveform = 0.2 * np.sin(time * (180 + 33 * index) * 2 * np.pi) * np.sin(time * 2 * np.pi)
        cases.append(dict(extractor(waveform, sampling_rate=rate, return_attention_mask=False, return_tensors="pt")))
    return cases, {"type": "ctc-waveform", "sample_rate": rate, "samples": 8000,
                   "processor": "preprocessor_config.json"}


def build(source, output, *, family, architecture):
    import inspect
    import numpy as np
    import onnxruntime as ort
    import torch
    from transformers import (
        AutoConfig, AutoModel, AutoModelForCTC, AutoModelForImageClassification,
        AutoModelForQuestionAnswering, AutoModelForSequenceClassification,
        AutoModelForTokenClassification,
    )

    config = AutoConfig.from_pretrained(source, local_files_only=True, trust_remote_code=False)
    if config.architectures != [architecture] or getattr(config, "auto_map", None):
        raise ValueError("The selected checkpoint requires a different or custom model implementation")
    factories = {"sequence-classification": AutoModelForSequenceClassification,
                 "token-classification": AutoModelForTokenClassification,
                 "extractive-qa": AutoModelForQuestionAnswering, "text-encoder": AutoModel,
                 "image-classification": AutoModelForImageClassification, "ctc-logits": AutoModelForCTC}
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if family == "ctc-logits":
        # SpecAugment is a training transformation. The inference contract
        # supplies no masks and the exported forward can omit this parameter.
        config.apply_spec_augment = False
        config.mask_time_prob = config.mask_feature_prob = 0.0
    load_options = {}
    if family == "text-encoder" and config.model_type in ("bert", "roberta", "xlm-roberta", "albert", "mpnet"):
        # The recipe returns hidden states. Some downstream checkpoints omit
        # the optional classifier pooler, which does not feed those states.
        load_options["add_pooling_layer"] = False
    model, loading = factories[family].from_pretrained(
        source, config=config, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=torch.float32,
        attn_implementation="eager", output_loading_info=True, **load_options)
    model.eval()
    if type(model).__name__ != architecture or any(loading.get(key) for key in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise ValueError("The native checkpoint does not supply all learned parameters for " + architecture)
    if sum(p.numel() for p in model.parameters()) > 400_000_000:
        raise ValueError("The native model exceeds the single-forward recipe parameter limit")
    if family == "image-classification":
        cases, recipe = image_examples(source)
    elif family == "ctc-logits":
        cases, recipe = audio_examples(source)
    else:
        cases, recipe = text_examples(source, output, config)
    inputs = [name for name in cases[0] if name in inspect.signature(model.forward).parameters]
    outputs = OUTPUTS[family]
    supported = {"input_ids", "attention_mask", "token_type_ids", "pixel_values", "input_values"}
    if not inputs or set(inputs) - supported:
        raise ValueError("Processor inputs differ from the supported forward contract")

    def get_outputs(value):
        return tuple(getattr(value, name) for name in outputs)

    # Capture the original model's forward outputs independent of ONNX export.
    with torch.inference_mode():
        native = [dict(zip(outputs, (value.detach().numpy().copy() for value in
                                     get_outputs(model(**{name: case[name] for name in inputs}))), strict=True))
                  for case in cases]

    class AcousticForward(torch.nn.Module):
        def __init__(self, acoustic):
            super().__init__()
            self.acoustic = acoustic

        def forward(self, input_values):
            network = self.acoustic.wav2vec2
            features = network.feature_extractor(input_values).transpose(1, 2)
            hidden, _ = network.feature_projection(features)
            encoder = network.encoder
            hidden = hidden + encoder.pos_conv_embed(hidden)
            if not config.do_stable_layer_norm:
                hidden = encoder.layer_norm(hidden)
            for layer in encoder.layers:
                hidden = layer(hidden, attention_mask=None)[0]
            if config.do_stable_layer_norm:
                hidden = encoder.layer_norm(hidden)
            return self.acoustic.lm_head(hidden)

    if config.model_type == "modernbert":
        # Translate masks inside the encoder. Sequence heads that use masked
        # mean pooling still need the original two-dimensional attention mask.
        encoder = model.base_model
        original_forward = encoder.forward

        def export_encoder(*args, attention_mask=None, **kwargs):
            index = torch.arange(attention_mask.shape[-1], device=attention_mask.device)
            keys = attention_mask[:, None, None, :].bool()
            local = (index[:, None] - index[None, :]).abs() <= config.sliding_window
            minimum = torch.finfo(torch.float32).min
            masks = {
                "full_attention": (~keys).to(torch.float32) * minimum,
                "sliding_attention": (~(keys & local[None, None, :, :])).to(torch.float32) * minimum,
            }
            return original_forward(*args, attention_mask=masks, **kwargs)

        encoder.forward = export_encoder

    class Forward(torch.nn.Module):
        def __init__(self, core):
            super().__init__()
            self.core = core

        def forward(self, *values):
            feed = dict(zip(inputs, values, strict=True))
            mask = feed.get("attention_mask")
            if mask is not None and config.model_type in ("bert", "roberta", "xlm-roberta", "distilbert", "albert", "electra"):
                feed["attention_mask"] = (1 - mask[:, None, None, :].float()) * torch.finfo(torch.float32).min
            return get_outputs(self.core(**feed))

    axes = {}
    if recipe["type"] == "fast-tokenizer":
        axes.update({name: {1: "tokens"} for name in inputs})
        if family != "sequence-classification":
            axes.update({name: {1: "tokens"} for name in outputs})
    graph = output / "model.onnx"
    # Trace a long example to exercise the truncation branch and allow shorter token sequences at runtime.
    trace = max(cases, key=lambda case: case[inputs[0]].numel())
    if family == "ctc-logits":
        if inputs != ["input_values"] or model.wav2vec2.adapter is not None:
            raise ValueError("The CTC export requires a single unpadded waveform and an adapter-free encoder")
        # Register all native weights so ONNX traces parameters rather than
        # materializing tensors captured by the forwarding method.
        export_model = AcousticForward(model)
        torch.nn.utils.parametrize.remove_parametrizations(model.wav2vec2.encoder.pos_conv_embed.conv, "weight")
    else:
        export_model = Forward(model)
    with torch.no_grad():
        torch.onnx.export(export_model.eval(), tuple(trace[name] for name in inputs),
                          str(graph), input_names=inputs, output_names=list(outputs), dynamic_axes=axes or None,
                          opset_version=17, dynamo=False, external_data=False)
    if config.model_type == "modernbert":
        encoder.forward = original_forward
        del original_forward, encoder
    del export_model, model
    gc.collect()
    if axes:
        # The legacy exporter may leave a symbolic batch dimension on an
        # output even though all graph inputs bind batch to one.
        import onnx

        exported = onnx.load(str(graph), load_external_data=False)
        for result in exported.graph.output:
            result.type.tensor_type.shape.dim[0].dim_value = 1
        onnx.save(exported, str(graph))
        del exported
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(graph), sess_options=options, providers=["CPUExecutionProvider"])
    graph_inputs = [value.name for value in session.get_inputs()]
    if not graph_inputs or set(graph_inputs) - set(inputs):
        raise ValueError("Export produced unexpected ONNX input names")

    fixtures = []
    max_error = 0.0
    for case, expected in zip(cases, native, strict=True):
        feed = {name: case[name].numpy() for name in graph_inputs}
        actual = session.run(list(outputs), feed)
        for name, array in zip(outputs, actual, strict=True):
            reference = expected[name]
            if array.shape != reference.shape or not np.isfinite(array).all() or not np.isfinite(reference).all():
                raise ValueError("Nonfinite values or shape mismatch against the native model")
            max_error = max(max_error, float(np.max(np.abs(array.astype("float64") - reference))))
            if name != "last_hidden_state" and not np.array_equal(array.argmax(axis=-1), reference.argmax(axis=-1)):
                raise ValueError("Highest-scoring index differs from the native model")
        # Vision arrays exceed the legacy tensor wire. The independent run still validates all of its logits.
        if family != "image-classification":
            fixtures.append({"inputs": {name: tensor(array) for name, array in feed.items()},
                             "outputs": {name: tensor(array) for name, array in expected.items()}})
    if max_error > TOLERANCE:
        raise ValueError(f"Maximum native output error {max_error} exceeds {TOLERANCE}")
    reference = {"engine": "transformers_native_forward", "transformers": version("transformers"),
                 "torch": version("torch"), "cases": len(cases), "max_absolute_error": max_error,
                 "tolerance": TOLERANCE, "architecture": architecture, "family": family}
    if fixtures:
        write(output / "forward-fixtures.json", fixtures)
    for name in ("config.json", "preprocessor_config.json"):
        path = source / name
        if path.is_file():
            (output / name).write_bytes(path.read_bytes())
    recipe.update(family=family, architecture=architecture, inputs=graph_inputs, outputs=list(outputs), batch=1,
                  labels=config.id2label if family in ("image-classification", "sequence-classification", "token-classification") else None)
    write(output / "input-recipe.json", recipe)
    return reference

"""Trusted, offline natural-input procedures over explicit ONNX networks.

These adapters never instantiate a Transformers network. Processor assets are
local-only, and every native session uses the broker's provider boundary.
"""
from __future__ import annotations
import math
from pathlib import Path
import time
import numpy as np
from ..backends import backend_for
from . import whisper_models
from . import florence, clap, ctc_asr, visual_models
from ..protocol import Fault
from . import text_rerankers
from .causal_lm import IDS as CAUSAL_LMS, T5_ID
from .masked_lm import IDS as MASKED_LMS
from .text_encoders import IDS as TEXT_ENCODERS


class Pipeline:
    def __init__(self, model, execution):
        self.model, self.execution = model, execution
        self.root = Path(model['artifact_path'])
        self.settings = model['contract']['settings']
        self.sessions = {}
        self.run_options = None
        self.context = None
        self.qualification_shapes = None
        for role, relative in model['networks'].items():
            entry = {'bundle_path': str(self.root), 'bundle_manifest': {'graph': {'path': relative}}, 'execution': execution}
            self.sessions[role] = backend_for(execution)(entry)
        self.load_processor()

    def load_processor(self):
        raise NotImplementedError

    def run(self, role, inputs, outputs=None):
        self.context.check()
        backend = self.sessions[role]
        expected = {v.name for v in backend.session.get_inputs()}
        if set(inputs) != expected:
            raise Fault('PROFILE_MISMATCH', 'Prepared inputs differ from the registered graph signature')
        values = backend.run(outputs, inputs, self.run_options)
        self.context.check()
        if self.qualification_shapes is not None and (
                outputs is None or set(outputs) == {item.name for item in backend.session.get_outputs()}):
            from .graph_contracts import record_shape_limit
            shapes = {name: list(array.shape) for name, array in inputs.items()}
            record_shape_limit(self.qualification_shapes.setdefault(role, []), shapes)
        names = outputs if outputs is not None else (v.name for v in backend.session.get_outputs())
        return dict(zip(names, values, strict=True))

    def graph_tensors(self, request, paths):
        from ..tensors import DTYPES, MAX_ELEMENTS, from_array
        from .graph_contracts import (WIRE_BYTES, session_contract, validate_graph_blob_sizes,
                                      validate_graph_inputs, validate_graph_outputs, variant_contracts)

        network = request['network']
        variant = next((item for item in self.model['variants']
                        if item['execution']['execution_id'] == self.execution['execution_id']), None)
        contract = variant_contracts(self.model, variant).get(network) if variant else None
        if contract is None or network not in self.sessions:
            raise Fault('PROFILE_MISMATCH', 'No tensor contract for the selected network')
        session = self.sessions[network].session
        if session_contract(session) != {k: contract[k] for k in ('inputs', 'outputs')}:
            raise Fault('PROFILE_MISMATCH', 'Loaded network differs from the qualified tensor contract')
        tensors = request['input']
        symbols = validate_graph_inputs(tensors, contract)
        validate_graph_blob_sizes(tensors, {token: path.stat().st_size for token, path in paths.items()})
        inputs = {}
        for name, tensor in tensors.items():
            if 'blob_id' in tensor:
                dtype = np.dtype(tensor['dtype']).newbyteorder('<')
                array = np.fromfile(paths[tensor['blob_id']], dtype=dtype, count=math.prod(tensor['shape']))
                if tensor['dtype'] == 'float32':
                    if not np.isfinite(array).all():
                        raise Fault('UNSUPPORTED_FORMAT', 'Float32 tensor blob contains a nonfinite value')
                elif array.min() < -(2**53-1) or array.max() > 2**53-1:
                    raise Fault('UNSUPPORTED_FORMAT', 'Int64 tensor blob exceeds the exact integer range')
                array = array.astype(tensor['dtype'], copy=False)
            else:
                array = np.asarray(tensor['values'], dtype=tensor['dtype'])
            inputs[name] = array.reshape(tensor['shape'])
        arrays = self.run(network, inputs, list(contract['outputs']))
        # Check allocation bounds before expanding native buffers into JSON numbers.
        total_bytes = 0
        for value in arrays.values():
            if not isinstance(value, np.ndarray) or str(value.dtype) not in DTYPES:
                raise Fault('PROFILE_MISMATCH', 'Network returned an unsupported tensor type')
            total_bytes += value.nbytes
            if value.size > MAX_ELEMENTS or total_bytes > WIRE_BYTES:
                raise Fault('INPUT_TOO_LARGE', 'Network outputs exceed the tensor transport budget')
        outputs = {name: from_array(value) for name, value in arrays.items()}
        validate_graph_outputs(outputs, contract, symbols)
        return {'task': 'tensor', 'network': network, 'outputs': outputs}

    def infer(self, request, paths, context):
        self.context = context
        self.run_options = next(iter(self.sessions.values())).new_run()
        started = time.monotonic()
        if request['task'] == 'tensor':
            value = self.graph_tensors(request, paths)
            used = {request['network']: self.sessions[request['network']]}
        else:
            value = self.process(request, paths)
            used = self.sessions
        for backend in used.values():
            if not backend.placement['verified']:
                backend.verify_placement()
        value['receipt'] = {'model_id': self.model['model_id'], 'execution_id': self.execution['execution_id'],
                            'placement': self.execution['device']['type'],
                            'effective_placement': {k: b.placement for k, b in used.items()},
                            'transformations': context.transforms, 'total_ms': round((time.monotonic()-started)*1000, 3)}
        if value['task'] == 'embedding' and self.model.get('vector_space_id'):
            value['receipt']['vector_space_id'] = self.model['vector_space_id']
        return value

    def cancel(self):
        if self.run_options is not None:
            self.run_options.terminate = True


def normalized(values):
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise Fault('WORKER_FAILED', 'Network returned nonfinite features')
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    if np.any(norms < 1e-12):
        raise Fault('WORKER_FAILED', 'Network returned degenerate features')
    return values/norms


PIPELINE_CLASSES = {
    **dict.fromkeys(text_rerankers.IDS, 'TextReranker'),
    **dict.fromkeys(ctc_asr.IDS, 'Wav2Vec2CTC'),
    florence.ID: 'Florence',
    clap.ID: 'Clap',
    **dict.fromkeys(CAUSAL_LMS, 'CausalLM'),
    T5_ID: 'T5',
    **dict.fromkeys(MASKED_LMS, 'MaskedLM'),
    **dict.fromkeys(TEXT_ENCODERS, 'TextEmbedding'),
    **dict.fromkeys(visual_models.IDS,'Clip'),
    **dict.fromkeys(visual_models.IMAGE_IDS,'ImageModel'),
    'siglip2.v1': 'SigLIP2',
    'siglip2-pillow.v1': 'SigLIP2Pillow',
    'qwen3vl.v1': 'QwenVL',
    **dict.fromkeys(whisper_models.IDS, 'Whisper'),
}


def create(model, execution):
    from .recipe_modules import stage

    recipe = model['recipe']
    implementation = stage(recipe, 'pipeline')
    return getattr(implementation, PIPELINE_CLASSES[recipe])(model, execution)


def __getattr__(name):
    # Older Python callers imported the SigLIP and Whisper classes from this module.
    from .recipe_modules import stage

    for recipe, class_name in PIPELINE_CLASSES.items():
        if name == class_name:
            return getattr(stage(recipe, 'pipeline'), class_name)
    raise AttributeError(name)

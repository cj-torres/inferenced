"""Trusted, offline natural-input procedures over explicit ONNX networks.

These adapters never instantiate a Transformers network. Processor assets are
local-only, and every native session uses the broker's provider boundary.
"""
from __future__ import annotations
from pathlib import Path
import time
import numpy as np
from ..backends import backend_for
from ..protocol import Fault
from .text_encoders import IDS as TEXT_ENCODERS


class Pipeline:
    def __init__(self, model, execution):
        self.model, self.execution = model, execution
        self.root = Path(model['artifact_path'])
        self.settings = model['contract']['settings']
        self.sessions = {}
        self.run_options = None
        self.context = None
        for role, relative in model['networks'].items():
            entry = {'bundle_path': str(self.root), 'bundle_manifest': {'graph': {'path': relative}}, 'execution': execution}
            self.sessions[role] = backend_for(execution)(entry)
        self.load_processor()

    def load_processor(self):
        raise NotImplementedError

    def run(self, role, inputs):
        self.context.check()
        backend = self.sessions[role]
        expected = {v.name for v in backend.session.get_inputs()}
        if set(inputs) != expected:
            raise Fault('PROFILE_MISMATCH', 'Prepared inputs differ from the registered graph signature')
        outputs = backend.run(None, inputs, self.run_options)
        self.context.check()
        return dict(zip((v.name for v in backend.session.get_outputs()), outputs))

    def infer(self, request, paths, context):
        self.context = context
        self.run_options = next(iter(self.sessions.values())).new_run()
        started = time.monotonic()
        value = self.process(request, paths)
        for backend in self.sessions.values():
            if not backend.placement['verified']:
                backend.verify_placement()
        value['receipt'] = {'model_id': self.model['model_id'], 'execution_id': self.execution['execution_id'],
                            'placement': self.execution['device']['type'],
                            'effective_placement': {k: b.placement for k, b in self.sessions.items()},
                            'transformations': context.transforms, 'total_ms': round((time.monotonic()-started)*1000, 3)}
        if self.model.get('vector_space_id'):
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
    **dict.fromkeys(TEXT_ENCODERS, 'TextEmbedding'),
    'siglip2.v1': 'SigLIP2',
    'siglip2-pillow.v1': 'SigLIP2Pillow',
    'qwen3vl.v1': 'QwenVL',
    'whisper.v1': 'Whisper',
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

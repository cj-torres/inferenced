"""Certify the actual serving pipeline against independently calculated vectors."""
import time

import numpy as np

from system_inference.appliance.media import Context
from system_inference.protocol import Fault

from .cases import cases


def compare(pipeline, kind, reference, fixtures):
    suite = cases(pipeline.settings['max_input_tokens'])
    results = reference['cases']
    if reference.get('kind') != kind or len(results) != len(suite):
        raise Fault('VALIDATION_FAILED', 'The reference suite differs from this text-embedding recipe')
    worst_error, min_cosine = 0.0, 1.0
    latencies = []
    for (name, purpose, texts), case in zip(suite, results, strict=True):
        if (case['name'], case['purpose'], case['texts']) != (name, purpose, texts):
            raise Fault('VALIDATION_FAILED', 'A qualification input differs from its reference')
        context = Context(time.monotonic() + 120)
        pipeline.context = context
        prepared = pipeline.prepare(texts, purpose)
        if (prepared['input_ids'].tolist() != case['input_ids']
                or prepared['attention_mask'].tolist() != case['attention_mask']
                or context.transforms[-1]['truncated'] != case['truncated']):
            raise Fault('VALIDATION_FAILED', 'Token IDs, padding or truncation differ from the reference')
        request = {'task': 'embedding', 'options': {'purpose': purpose},
                   'input': {'items': [{'parts': [{'type': 'text', 'text': text}]} for text in texts]}}
        started = time.monotonic()
        actual = np.asarray(pipeline.process(request, {})['vectors'], dtype=np.float64)
        latencies.append((time.monotonic() - started) * 1000)
        expected = np.asarray(case['vectors'], dtype=np.float64)
        if (actual.shape != (len(texts), pipeline.settings['dimension']) or actual.shape != expected.shape
                or not np.isfinite(actual).all() or not np.isfinite(expected).all()):
            raise Fault('VALIDATION_FAILED', 'The vector shape or values are invalid')
        error = float(np.abs(actual - expected).max())
        norm = np.linalg.norm(actual, axis=1)
        reference_norm = np.linalg.norm(expected, axis=1)
        if np.any(norm <= 1e-12) or np.any(reference_norm <= 1e-12):
            raise Fault('VALIDATION_FAILED', 'Encountered degenerate text embeddings')
        if pipeline.settings['normalization'] != 'none' and (not np.allclose(norm, 1, atol=1e-6, rtol=0)
                or not np.allclose(reference_norm, 1, atol=1e-6, rtol=0)):
            raise Fault('VALIDATION_FAILED', 'Expected unit-length text embeddings')
        cosine = float(((actual * expected).sum(axis=1) / (norm * reference_norm)).min())
        if error > 1e-4 or cosine < 0.99999:
            raise Fault('VALIDATION_FAILED', 'Sentence embeddings differ from the original checkpoint')
        worst_error = max(worst_error, error)
        min_cosine = min(min_cosine, cosine)
    return {
        'cases': len(suite), 'vectors': sum(len(texts) for _, _, texts in suite),
        'maximum_absolute_error': worst_error, 'minimum_cosine_similarity': min_cosine,
        'reference_engine': reference['reference'], 'inference_ms': float(np.percentile(latencies, 95)),
        'effective_placement': {role: backend.verify_placement() for role, backend in pipeline.sessions.items()},
    }

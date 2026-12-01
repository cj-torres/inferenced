"""Qualify token identities, masked-position ranking and full-vocabulary probabilities."""
import time
import numpy as np
from system_inference.appliance.media import Context
from system_inference.protocol import Fault
from .cases import cases


def compare(pipeline, kind, reference, fixtures):
    suite = cases(pipeline.settings['mask'])
    if reference.get('kind') != kind or len(reference['cases']) != len(suite):
        raise Fault('VALIDATION_FAILED', 'Masked language reference cases are incomplete')
    worst, times = 0.0, []
    for (query, candidates), row in zip(suite, reference['cases'], strict=True):
        pipeline.context = Context(time.monotonic() + 120)
        ids, index, replacements = pipeline.prepare(query, candidates)
        if (ids, index, replacements) != (row['input_ids'], row['index'], row['candidate_ids']):
            raise Fault('VALIDATION_FAILED', 'Masked language tokenization differs from the native checkpoint')
        start = time.monotonic()
        probabilities = pipeline.distribution(ids, index)
        times.append((time.monotonic() - start) * 1000)
        top = np.argsort(-probabilities)[:5]
        expected = np.array([*row['scores'], *row['top_scores']])
        actual = probabilities[[*replacements, *top]]
        error = float(np.max(np.abs(expected - actual)))
        if top.tolist() != row['top_ids'] or not np.isfinite(error) or error > 0.0001:
            raise Fault('VALIDATION_FAILED', 'Masked language ranking or probabilities differ from the native checkpoint')
        worst = max(worst, error)
    return {'cases': len(suite), 'maximum_absolute_error': worst, 'reference_engine': reference['reference'],
            'effective_placement': {key: session.verify_placement() for key, session in pipeline.sessions.items()},
            'inference_ms': float(np.percentile(times, 95))}

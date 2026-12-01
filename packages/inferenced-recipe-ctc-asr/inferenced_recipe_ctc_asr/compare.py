"""Qualify preprocessing, acoustic logits, every greedy frame ID and final transcript."""
import time
import numpy as np
from system_inference.appliance.media import Context
from system_inference.protocol import Fault
from .cases import cases, sample_logits
from .pipeline import decode, normalize


def compare(pipeline, kind, reference, fixtures):
    suite = cases(pipeline.settings['language'], fixtures)
    if reference.get('kind') != kind or set(reference['cases']) != set(suite):
        raise Fault('VALIDATION_FAILED', 'CTC reference is incomplete or belongs to another checkpoint')
    times = []
    worst = 0.0
    for name, samples in suite.items():
        pipeline.context = Context(time.monotonic() + 120)
        row = reference['cases'][name]
        start = time.monotonic()
        logits = pipeline.logits(samples)
        times.append((time.monotonic() - start) * 1000)
        error = float(np.max(np.abs(sample_logits(logits) - row['sampled_logits'])))
        ids = logits.argmax(axis=-1).tolist()
        if (not np.isfinite(error) or error > .003 or ids != row['ids']
                or decode(ids, pipeline.vocabulary, pipeline.blank) != row['text']
                or not np.allclose(normalize(samples)[0,::139], row['features'], rtol=0, atol=1e-6)):
            raise Fault('VALIDATION_FAILED', f'CTC features, logits, greedy frame IDs or transcript differ for {name}')
        if name == 'speech' and not row['text'].strip():
            raise Fault('VALIDATION_FAILED', 'CTC source returned an empty transcript for the recorded speech')
        worst = max(worst, error)
    return {'cases':len(suite), 'maximum_absolute_error':worst, 'frame_ids_exact':True, 'transcripts_exact':True,
            'reference_engine':reference['reference'], 'inference_ms':float(np.percentile(times,95)),
            'effective_placement':{role:session.verify_placement() for role,session in pipeline.sessions.items()}}

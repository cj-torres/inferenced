"""Check pair tokenization, raw logits and order against the original checkpoint."""
import time
import numpy as np

from system_inference.appliance.media import Context
from system_inference.protocol import Fault
from .reranker_cases import cases


def compare(pipeline, kind, reference, fixtures):
    suite = cases()
    if reference.get('kind') != kind or len(reference['cases']) != len(suite):
        raise Fault('VALIDATION_FAILED', 'Reranker reference differs from the requested recipe')
    error = 0.0
    elapsed = []
    for (name, query, texts), case in zip(suite, reference['cases'], strict=True):
        pipeline.context = Context(time.monotonic() + 160)
        inputs = pipeline.prepare(query, texts)
        if (name != case['name'] or {k:v.tolist() for k,v in inputs.items()} != case['tokens']
                or pipeline.context.transforms[-1]['truncated'] != case['truncated']):
            raise Fault('VALIDATION_FAILED', 'Reranker text-pair tokenization differs from the reference')
        item = lambda text: {'parts':[{'type':'text','text':text}]}
        start = time.monotonic()
        value = pipeline.process({'task':'scoring','input':{'query':item(query),'candidates':[item(t) for t in texts]}}, {})
        elapsed.append((time.monotonic()-start)*1000)
        actual, expected = np.asarray(value['scores']), np.asarray(case['scores'])
        if actual.shape != (len(texts),) or actual.shape != expected.shape or not np.isfinite(expected).all():
            raise Fault('VALIDATION_FAILED', 'Reranker reference score count or values are invalid')
        error = max(error, float(np.abs(actual-expected).max()))
    if error > 5e-4:
        raise Fault('VALIDATION_FAILED', f'Reranker logits differ from the original checkpoint (maximum error {error:.6g})')
    return {'cases':len(suite), 'pairs':sum(len(texts) for _,_,texts in suite), 'maximum_absolute_error':error,
            'reference_engine':reference['reference'], 'inference_ms':float(np.percentile(elapsed,95)),
            'effective_placement':{role:backend.verify_placement() for role,backend in pipeline.sessions.items()}}

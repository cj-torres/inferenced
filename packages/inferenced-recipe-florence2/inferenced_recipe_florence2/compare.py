"""Prove image preprocessing and greedy caption parity with native inference."""
import time
import numpy as np
from system_inference.appliance.media import Context
from system_inference.protocol import Fault
from .cases import cases
from .pipeline import preprocess


def compare(pipeline, kind, reference, fixtures):
    if reference.get('kind') != kind or len(reference['cases']) != 2:
        raise Fault('VALIDATION_FAILED', 'Florence caption reference cases are incomplete')
    worst, times = 0., []
    for (name,image), row in zip(cases(), reference['cases'], strict=True):
        pipeline.context = Context(time.monotonic()+180)
        start = time.monotonic()
        pixels = preprocess(image)
        tokens, values, text = pipeline.caption(pixels,48)
        times.append((time.monotonic()-start)*1000)
        if (row['name'] != name or row['prompt_ids'] != pipeline.prompt_ids or row['tokens'] != tokens
                or row['text'] != text or not np.allclose(pixels[0,:,::85,::79],row['pixels'],rtol=0,atol=1e-6)):
            raise Fault('VALIDATION_FAILED', 'Florence image preprocessing or caption differs from the native model')
        error = float(np.max(np.abs(np.asarray(values)-row['logits'])))
        if not np.isfinite(error) or error > .02:
            raise Fault('VALIDATION_FAILED','Florence token logits differ from the native model')
        worst = max(worst,error)
    return {'cases':len(times),'maximum_absolute_error':worst,'reference_engine':reference['reference'],
            'inference_ms':float(np.percentile(times,95)),
            'effective_placement':{k:s.verify_placement() for k,s in pipeline.sessions.items()}}

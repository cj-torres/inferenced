"""Compare every generated token and its logit with native greedy decoding."""
import time
import numpy as np
from system_inference.appliance.media import Context
from system_inference.protocol import Fault
from .cases import CASES, T5_CASES
from system_inference.appliance.causal_lm import T5


def compare(pipeline, kind, reference, fixtures):
    fixtures = T5_CASES if kind == T5 else CASES
    if reference['kind'] != kind or len(reference['cases']) != len(fixtures):
        raise Fault('VALIDATION_FAILED','Incomplete native generation reference')
    worst, times = 0.0, []
    for (text, count), row in zip(fixtures, reference['cases'], strict=True):
        pipeline.context=Context(time.monotonic()+180)
        start=time.monotonic()
        prompt, tokens, logits, _ = pipeline.decode(text, count)
        times.append((time.monotonic()-start)*1000)
        if (prompt != row['prompt_ids'] or tokens != row['tokens']
                or pipeline.tokenizer.decode(tokens, skip_special_tokens=True) != row['text']):
            raise Fault('VALIDATION_FAILED','Generated token IDs or decoded text differ from the original checkpoint')
        error=float(np.max(np.abs(np.asarray(logits)-row['selected_logits'])))
        if not np.isfinite(error) or error > 0.02:
            raise Fault('VALIDATION_FAILED','Next-token logits differ from the native checkpoint')
        worst=max(worst,error)
    return {'cases':len(fixtures),'maximum_absolute_error':worst,'reference_engine':reference['reference'],
            'inference_ms':float(np.percentile(times,95)),
            'effective_placement':{role:s.verify_placement() for role,s in pipeline.sessions.items()}}

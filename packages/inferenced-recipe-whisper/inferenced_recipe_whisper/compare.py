"""Compare prepared ONNX execution with independent original-checkpoint outputs."""
from . import fixture_directory
import time

import numpy as np
from system_inference.appliance.media import Context
from system_inference.protocol import Fault


def compare(pipeline,kind,reference,fixtures):
    cases=reference['cases'];errors=[];latencies=[];quality=[];timestamp_errors=[];truncated_cases=[]
    import soundfile as sf
    fixtures = fixture_directory(fixtures)
    for case in cases:
        samples,sr=sf.read(fixtures/case['audio'],dtype='float32')
        actual=pipeline.features(samples,sampling_rate=sr,return_tensors='np')['input_features']
        feature_error=float(np.max(np.abs(actual-np.asarray(case['features'],dtype=np.float32))));errors.append(feature_error)
        if feature_error>1e-4:raise Fault('VALIDATION_FAILED','Audio features differ from source processor')
        pipeline.context=Context(time.monotonic()+600)
        start=time.monotonic();tokens,language=pipeline.decode_window(samples,case.get('language'),case.get('timestamps',False));latencies.append((time.monotonic()-start)*1000)
        text=pipeline.tokenizer.decode(tokens,skip_special_tokens=True)
        if text.strip()!=case['text'].strip():
            raise Fault('VALIDATION_FAILED','Greedy transcript differs from original checkpoint')
        if pipeline.settings.get('on_token_limit') == 'truncate':
            limit = pipeline.settings['max_output_tokens']
            if (len(tokens) == limit) != (len(case['tokens'][0]) == limit):
                raise Fault('VALIDATION_FAILED','Whisper truncation differs from the original checkpoint')
            if len(tokens) == limit:
                truncated_cases.append(case['audio'])
        if case.get('timestamps'):
            begin=pipeline.generation['no_timestamps_token_id']+1
            actual_times=[t for t in tokens if t>=begin];expected_times=[t for t in case['tokens'][0] if t>=begin]
            if len(actual_times)!=len(expected_times):raise Fault('VALIDATION_FAILED','Whisper timestamp cardinality differs from source')
            difference=max((abs(a-b)*.02 for a,b in zip(actual_times,expected_times)),default=0)
            if difference>.04:raise Fault('VALIDATION_FAILED','Whisper timestamps differ beyond the declared 40 ms tolerance')
            timestamp_errors.append(difference)
        if 'expected_text' in case:
            from .speech_metrics import metrics
            # Ground-truth quality is observational. Certification checks
            # fidelity to the original checkpoint, not whether its answer
            # is desirable or correct. Never rewrite a model's transcript.
            observed=metrics(case['expected_text'],text)
            quality.append({'audio':case['audio'],**observed,'source_silence_hallucination':not np.any(samples) and bool(text.strip())})
    placement={role:backend.verify_placement() for role,backend in pipeline.sessions.items()}
    return {'cases':len(cases),'maximum_absolute_error':max(errors,default=0),'reference_engine':reference['reference'],
            'truncated_cases':truncated_cases,
            'effective_placement':placement,'inference_ms':float(np.percentile(latencies,95)),'speech_quality':quality,'maximum_timestamp_error_seconds':max(timestamp_errors,default=0)}

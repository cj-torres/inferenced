"""Certify CLAP tokenization, audio frontend, scores and label ordering."""
import time
import numpy as np
from system_inference.appliance.media import Context
from system_inference.protocol import Fault
from .cases import cases, samples_for_comparison
from .pipeline import short_features


def compare(pipeline, kind, reference, fixtures):
    suite = list(cases())
    if reference.get('kind') != kind or len(reference['cases']) != len(suite):
        raise Fault('VALIDATION_FAILED', 'CLAP reference cases are incomplete')
    worst = 0.0
    feature_error = 0.0
    times = []
    for (samples, captions), row in zip(suite, reference['cases'], strict=True):
        pipeline.context = Context(time.monotonic() + 120)
        start = time.monotonic()
        features = short_features(samples, pipeline.filters)
        encoded = pipeline.encode(captions)
        if [v.ids for v in encoded] != row['ids']:
            raise Fault('VALIDATION_FAILED', 'CLAP label token IDs differ from the native checkpoint')
        actual = np.asarray(pipeline.score(features, encoded))
        times.append((time.monotonic()-start)*1000)
        expected = np.asarray(row['scores'])
        mel_error = np.max(np.abs(np.array(samples_for_comparison(features))-np.asarray(row['features'])))
        error = np.max(np.abs(actual-expected))
        if (not np.isfinite([mel_error,error]).all() or mel_error > .001 or error > .005
                or not np.array_equal(np.argsort(actual), np.argsort(expected))):
            raise Fault('VALIDATION_FAILED', 'CLAP audio features, label ordering or logits differ from native fusion')
        worst = max(worst, float(error))
        feature_error = max(feature_error, float(mel_error))
    return {'cases': len(suite), 'maximum_absolute_error': worst, 'maximum_feature_error': feature_error,
            'reference_engine': reference['reference'], 'inference_ms': float(np.percentile(times,95)),
            'effective_placement': {key: session.verify_placement() for key,session in pipeline.sessions.items()}}

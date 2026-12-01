"""Validate all selected native image outputs and the serving processor."""
from pathlib import Path
import time
import numpy as np
from PIL import Image
from system_inference.appliance.media import Context
from system_inference.protocol import Fault


def compare(pipeline,kind,reference,fixtures):
    if reference.get('kind')!=kind or reference['images']!=['red.png','green.png','blue.png']:
        raise Fault('VALIDATION_FAILED','Image reference differs from the reviewed model')
    pixel_error=0.;output_error=0.;elapsed=[];top=[]
    for i,name in enumerate(reference['images']):
        path=Path(fixtures)/name
        started=time.monotonic();pipeline.context=Context(started+120)
        with Image.open(path) as img:
            features=pipeline.prepare(img.convert('RGB'))
        pixel_error=max(pixel_error,float(np.max(np.abs(features[0]-np.asarray(reference['pixels'][i],np.float32)))))
        actual=pipeline.run('image',{'pixel_values':features})['features'][0]
        expected=np.asarray(reference['features'][i],np.float32)
        if actual.shape!=expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
            raise Fault('VALIDATION_FAILED','Incorrect vision output shape or values')
        output_error=max(output_error,float(np.max(np.abs(actual-expected))))
        elapsed.append((time.monotonic()-started)*1000)
        if kind=='vit-imagenet':
            if expected.shape!=(1000,) or int(np.argmax(actual))!=int(np.argmax(expected)):
                raise Fault('VALIDATION_FAILED','ONNX image classification disagrees with the source model')
            top.append(int(np.argmax(actual)))
        elif expected.shape!=(768,) or not np.isclose(np.linalg.norm(actual),1,atol=1e-5):
            raise Fault('VALIDATION_FAILED','Invalid DINOv2 CLS embedding')
    if pixel_error>1e-6 or output_error>(1e-3 if kind=='vit-imagenet' else 1e-4):
        raise Fault('VALIDATION_FAILED',f'Vision outputs disagree with the native reference (pixel {pixel_error}, output {output_error})')
    return {'cases':len(elapsed),'maximum_absolute_error':output_error,'maximum_pixel_error':pixel_error,
            'reference_top_classes':top,'reference_engine':reference['reference'],
            'inference_ms':float(np.percentile(elapsed,95)),
            'effective_placement':{k:backend.verify_placement() for k,backend in pipeline.sessions.items()}}

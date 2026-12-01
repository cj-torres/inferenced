"""Compare prepared ONNX execution with independent original-checkpoint outputs."""
from pathlib import Path
import time

import numpy as np
from system_inference.appliance.media import Context
from system_inference.protocol import Fault


def compare(pipeline,kind,reference,fixtures):
    cases = reference['cases']
    errors = []
    latencies = []
    if reference.get('kind') != kind:
        raise Fault('VALIDATION_FAILED', 'Reference processor differs from the requested SigLIP recipe')
    for case in cases:
        for index,text in enumerate(case['texts']):
            started=time.monotonic()
            ctx=Context(time.monotonic()+120);pipeline.context=ctx
            _,prepared=pipeline.prepare({'parts':[{'type':'text','text':text}]},{})
            if prepared['input_ids'].tolist()!=[case['input_ids'][index]]:raise Fault('VALIDATION_FAILED','Tokenizer differs from independent reference')
            _,image=pipeline.prepare({'parts':[{'type':'image','blob_id':'b_reference'}]},{'b_reference':Path(fixtures)/case['images'][index]})
            pixel_error=float(np.max(np.abs(image['pixel_values']-np.asarray(case['pixel_values'][index],dtype=np.float32)[None])))
            if pixel_error>1e-6:raise Fault('VALIDATION_FAILED','Image features differ from independent processor')
            inputs={'input_ids':prepared['input_ids'],'pixel_values':image['pixel_values']}
            output=pipeline.run('model',inputs);latencies.append((time.monotonic()-started)*1000)
            for name in ('text_embeds','image_embeds'):
                actual=np.asarray(output[name][0],dtype=np.float64);expected=np.asarray(case[name][index],dtype=np.float64)
                error=float(np.max(np.abs(actual-expected)));errors.append(error)
                cosine=float(actual@expected/(np.linalg.norm(actual)*np.linalg.norm(expected)))
                if error>.002 or cosine<.9999:raise Fault('VALIDATION_FAILED','Embedding differs from original checkpoint')
            error=abs(float(output['logits_per_text'][0,0])-case['logits_per_text'][index][index]);errors.append(error)
            if error>.005:raise Fault('VALIDATION_FAILED','Pairwise score differs from original checkpoint')
    placement={role:backend.verify_placement() for role,backend in pipeline.sessions.items()}
    return {'cases':len(cases),'maximum_absolute_error':max(errors,default=0),'reference_engine':reference['reference'],
            'effective_placement':placement,'inference_ms':float(np.percentile(latencies,95)),'speech_quality':[],'maximum_timestamp_error_seconds':0}

"""Qwen CPU/CUDA comparisons against independent original-network fixtures."""
from pathlib import Path
import time
import numpy as np
from system_inference.registry import hash_file
from system_inference.protocol import Fault
from system_inference.appliance.media import Context
from system_inference.appliance.pipelines import normalized


def compare(pipeline,kind,reference,fixtures):
    errors=[];times=[];near_ties=0
    for case in reference['cases']:
        if hash_file(case['arrays'])!=case['arrays_sha256']:raise Fault('VALIDATION_FAILED','Reference arrays changed')
        expected=np.load(case['arrays'],allow_pickle=False)
        parts=[];paths={}
        for index,part in enumerate(case['parts']):
            if part['type']=='text':parts.append(part)
            else:
                key=f'b_reference_{index}';paths[key]=Path(fixtures)/part['file'];parts.append({'type':part['type'],'blob_id':key,**({'use':'visual'} if part['type']=='video' else {})})
        messages=[]
        if reference['task']=='embedding':messages.append({'role':'system','content':[{'type':'text','text':pipeline.settings['instruction']}]})
        messages.append({'role':'user','content':parts})
        pipeline.context=Context(time.monotonic()+600);start=time.monotonic()
        prepared,positions,delta=pipeline.prepare_messages(messages,paths)
        for key,value in prepared.items():
            if key not in expected or value.shape!=expected[key].shape:raise Fault('VALIDATION_FAILED','Qwen processor shape differs from source')
            error=float(np.max(np.abs(value-expected[key]))) if value.size else 0
            if error>1e-6:raise Fault('VALIDATION_FAILED','Qwen processor differs from original source')
        if not np.array_equal(positions,expected['position_ids']) or delta!=int(expected['rope_delta'].item()):raise Fault('VALIDATION_FAILED','Qwen rotary positions differ from original source')
        output,past=pipeline.forward(prepared,positions)
        if reference['task']=='embedding':
            actual=normalized(output['last_hidden'][:,0,:]);wanted=expected['embedding'];error=float(np.max(np.abs(actual-wanted)));errors.append(error)
            if error>.002 or float((actual*wanted).sum())<.9999:raise Fault('VALIDATION_FAILED','Qwen embedding differs from original checkpoint')
        else:
            error=float(np.max(np.abs(output['logits'][0,-1]-expected['first_logits'][0])));errors.append(error)
            if error>.05:raise Fault('VALIDATION_FAILED','Qwen prefill logits differ from original checkpoint')
            count=prepared['input_ids'].shape[1]
            for step,token in enumerate(expected['tokens'][0]):
                logits=output['logits'][0,-1];indices=expected['top_indices'][step];values=expected['top_values'][step]
                error=float(np.max(np.abs(logits[indices]-values)));errors.append(error)
                if error>.05:raise Fault('VALIDATION_FAILED','Qwen cached decode logits differ from original checkpoint')
                chosen=int(np.argmax(logits))
                if chosen!=token:
                    matches=np.flatnonzero(indices==chosen)
                    if not len(matches) or float(values[0]-values[matches[0]])>.05:raise Fault('VALIDATION_FAILED','Qwen greedy token differs outside the declared near-tie tolerance')
                    near_ties+=1
                # Teacher forcing keeps subsequent numerical comparisons on the
                # same reference prefix even when a declared near-tie occurs.
                if step+1<len(expected['tokens'][0]):
                    prepared={'input_ids':np.asarray([[token]],dtype=np.int64)};positions=np.full((3,1,1),count+step+delta,dtype=np.int64)
                    output,past=pipeline.forward(prepared,positions,past)
        times.append((time.monotonic()-start)*1000)
    placement={role:backend.verify_placement() for role,backend in pipeline.sessions.items()}
    return {'cases':len(reference['cases']),'maximum_absolute_error':max(errors,default=0),'reference_engine':reference['reference'],
            'effective_placement':placement,'inference_ms':float(np.percentile(times,95)),'near_tie_tokens':near_ties,'near_tie_logit_tolerance':.05,'timing_scope':'decode_processor_and_all_network_roles'}

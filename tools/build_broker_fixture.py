"""Build a deterministic non-embedding ONNX fixture with NumPy references.

Only development artifacts are created. No installed registry is modified.
"""
import copy
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from system_inference.registry import canonical,digest,hash_file,validate_entry


def build(destination, gpu=False):
    import numpy as np
    import onnx
    from onnx import helper, TensorProto, numpy_helper
    from system_inference.worker import Pipeline,execution_record
    from system_inference.hardware import discover
    destination=Path(destination).resolve();destination.mkdir(mode=0o700,parents=True,exist_ok=False)
    bundle=destination/'bundle';bundle.mkdir()
    weights=np.asarray([[1,2,-1],[0,1,.5],[2,-1,1],[1,0,2]],dtype=np.float32)
    bias=np.asarray([.25,-.5,1],dtype=np.float32)
    graph=helper.make_graph([helper.make_node('MatMul',['x','weight'],['linear']),helper.make_node('Add',['linear','bias'],['shifted']),helper.make_node('Relu',['shifted'],['y'])], 'fixture',
        [helper.make_tensor_value_info('x',TensorProto.FLOAT,['batch',4])],
        [helper.make_tensor_value_info('y',TensorProto.FLOAT,['batch',3])],
        [numpy_helper.from_array(weights,'weight'),numpy_helper.from_array(bias,'bias')])
    model=helper.make_model(graph,opset_imports=[helper.make_opsetid('',17)]);model.ir_version=10
    onnx.save(model,bundle/'model.onnx')
    from system_inference.tensors import from_array
    cases=[]
    for batch in range(1,9):
        x=(np.arange(batch*4,dtype=np.float32).reshape(batch,4)-7)/3
        cases.append({'inputs':{'x':from_array(x)},'outputs':{'y':from_array(np.maximum(x@weights+bias,0))}})
    fixture={'version':1,'baseline':{'engine':'numpy','revision':'fixture-v1'},'cases':cases}
    (bundle/'reference.json').write_bytes(canonical(fixture))
    contract={'version':1,'task':'onnx_tensor','family':'affine-relu-test','source_revision':'fixture-v1','baseline_graph_sha256':hash_file(bundle/'model.onnx'),
        'inputs':{'x':{'dtype':'float32','shape':[[1,8],4]}},'outputs':{'y':{'dtype':'float32','shape':[[1,8],3]}},
        'reference':{'version':1,'path':'reference.json','sha256':hash_file(bundle/'reference.json'),'max_absolute_error':.00001,'minimum_cosine':1,'norm_tolerance':.001,'retrieval_top_k':1,'minimum_top_k_overlap':1}}
    manifest={'version':1,'files':[{'path':p.name,'size':p.stat().st_size,'sha256':hash_file(p)} for p in sorted(bundle.iterdir())],
        'provenance':{'source':'local deterministic arithmetic fixture','revision':'fixture-v1','license':'MIT','imported_from':'tools/build_broker_fixture.py'},
        'graph':{'path':'model.onnx','inputs':['x'],'outputs':['y'],'external_data':[],'allowed_domains':['']}}
    bundle_id=digest('bundle',manifest);profile=digest('semantic-profile',contract)
    entries=[]
    for provider in ['CPUExecutionProvider']+(['CUDAExecutionProvider'] if gpu else []):
        target={'version':2,'provider':provider,'provider_options':{},'device':{'id':'cpu'},'cpu_graph_fallback':'deny'}
        if provider=='CUDAExecutionProvider':
            device=next(d for d in discover() if d.provider==provider and d.accessible)
            target['device']['id']=device.id
            target['provider_options']={'device_id':device.index,'gpu_mem_limit':512*1024**2,'use_tf32':0,'do_copy_in_default_stream':1}
        execution=execution_record(contract,bundle_id,target);eid=digest('execution',execution)
        entry={'profile_id':profile,'model_name':'affine-demo','state':'APPROVED','bundle_id':bundle_id,'bundle_path':str(bundle),'contract':contract,'bundle_manifest':manifest,'execution':execution,
               'resident_memory_bytes':256*1024**2,'load_memory_bytes':(1536 if provider!='CPUExecutionProvider' else 512)*1024**2,'device_memory_bytes':2*1024**3 if provider!='CPUExecutionProvider' else 0}
        start=time.perf_counter();pipeline=Pipeline(entry);load=(time.perf_counter()-start)*1000
        evidence=pipeline.compatibility(fixture);pipeline.backend.verify_placement()
        samples=[]
        for _ in range(20):
            start=time.perf_counter();pipeline.run(cases[-1]['inputs']);samples.append((time.perf_counter()-start)*1000)
        entry['certificate']={'version':1,'profile_id':profile,'bundle_id':bundle_id,'execution_id':eid,'fixtures_sha256':contract['reference']['sha256'],'status':'PASS','evidence':evidence}
        entry['performance']={'execution_id':eid,'load_ms':load,'interactive_p95_ms':sorted(samples)[18],'background_p95_ms':sorted(samples)[18],'samples':20}
        validate_entry(entry);entries.append(entry)
    doc={'version':2,'revision':1,'profiles':[entries[0]],'executions':entries[1:]}
    (destination/'registry.json').write_bytes(canonical(doc))
    return doc,fixture


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('destination');parser.add_argument('--gpu',action='store_true')
    args=parser.parse_args();doc,_=build(args.destination,args.gpu)
    print(canonical({'profile_id':doc['profiles'][0]['profile_id'],'executions':len(doc['executions'])+1}).decode())

"""Certify an execution through the actual isolated broker/worker path.

Produces an inert digest-bound proposal. Publication is a separate operation.
"""
import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from .registry import canonical,digest,strict_json,validate_contract,validate_entry,fail


async def evaluate(entry, workspace):
    from .config import load_config
    from .server import Supervisor
    from .client import Client
    registry=workspace/'registry.json';registry.write_bytes(canonical({'version':2,'revision':1,'profiles':[entry],'executions':[]}))
    config={'version':1,'production':False,'socket_path':str(workspace/'i.sock'),'registry_path':str(registry),'state_dir':str(workspace/'state'),
        'runtime_python':sys.executable,'runtime_roots':[sys.base_prefix,sys.prefix],
        'identities':{str(os.getuid()):{'profiles':[entry['profile_id']],'purposes':['query','document','run'],'classes':['interactive','background']}},
        'limits':{'memory_bytes':entry['load_memory_bytes']+512*1024**2,'max_sessions':1,'background_cpu_pressure':100,'load_timeout_seconds':120},
        'device_budgets':{entry['execution']['device']['id']:entry['device_memory_bytes']} if entry['device_memory_bytes'] else {}}
    cfg=workspace/'config.json';cfg.write_bytes(canonical(config));server=Supervisor(load_config(cfg));await server.start()
    fixture=strict_json((Path(entry['bundle_path'])/entry['contract']['reference']['path']).read_bytes())
    def measure():
        with Client(config['socket_path'],max_retries=0) as client:
            start=time.perf_counter()
            with client.load(entry['profile_id'],device_kind=entry['execution']['device']['type'],cpu_graph_fallback=entry['execution']['cpu_graph_fallback']) as model:
                load=(time.perf_counter()-start)*1000
                results={};shapes=[]
                for mode,batch in [('interactive',1),('background',8)]:
                    samples=[]
                    for _ in range(5):
                        start=time.perf_counter()
                        if entry['contract']['task']=='onnx_tensor':model.run(fixture['cases'][-1]['inputs'],timeout_ms=60000)
                        else:model.embed(['A system broker measures hardware before choosing execution.']*batch,purpose='query' if batch==1 else 'document',timeout_ms=60000)
                        samples.append((time.perf_counter()-start)*1000)
                    results[mode+'_p95_ms']=max(samples)
                if entry['contract']['task']=='text_embedding':
                    maximum=entry['contract']['max_input_tokens']
                    for length in (min(32,maximum),min(128,maximum),maximum):
                        # Public synthetic workload; returned actual token counts
                        # describe the measurement instead of assuming word=token.
                        samples=[];counts=[]
                        for _ in range(5):
                            start=time.perf_counter();result=model.embed(['hardware '*length],purpose='query',timeout_ms=60000)
                            samples.append((time.perf_counter()-start)*1000);counts=result.token_counts
                        shapes.append({'batch':1,'tokens':max(counts),'p95_ms':max(samples),'samples':5})
                return {'load_ms':load,**results,'samples':5},model.receipt,shapes
    try:
        performance,receipt,shapes=await asyncio.to_thread(measure)
        evidence=receipt['compatibility']
        return performance,evidence,{'effective_placement':receipt['effective_placement'],'shape_measurements':shapes,'containment':server.resources.status()}
    finally:await server.close()


def certify(prepared,name,provider,proposal,*,load_memory_mib=8192,device_memory_mib=8192,cpu_graph_fallback='allow'):
    from .hardware import discover
    from .worker import execution_record
    if os.geteuid()==0:fail('Run model evaluation as an unprivileged operator')
    prepared=Path(prepared).resolve();proposal=Path(proposal).absolute()
    if proposal.exists():fail('Certification proposal already exists')
    contract=strict_json((prepared/'contract.json').read_bytes());manifest=strict_json((prepared/'manifest.json').read_bytes());validate_contract(contract)
    if not 512<=load_memory_mib<=16384 or not 512<=device_memory_mib<=16384:fail('Certification reservation is out of bounds')
    devices=[d for d in discover() if d.provider==provider and d.accessible]
    if not devices:fail('Requested certification device is unavailable','BACKEND_UNAVAILABLE')
    device=devices[0];target={'version':2,'provider':provider,'provider_options':{},'device':{'id':device.id},'cpu_graph_fallback':cpu_graph_fallback if device.kind!='cpu' else 'deny'}
    if provider=='CUDAExecutionProvider':target['provider_options']={'device_id':device.index,'gpu_mem_limit':(device_memory_mib//2)*1024**2,'use_tf32':0,'do_copy_in_default_stream':1}
    if provider=='OpenVINOExecutionProvider':target['provider_options']={'device_type':'NPU','load_config':'{"NPU":{"INFERENCE_PRECISION_HINT":"f16"}}'}
    bundle_id=digest('bundle',manifest);profile=digest('semantic-profile',contract)
    execution=execution_record(contract,bundle_id,target);eid=digest('execution',execution)
    fixture=strict_json((prepared/'bundle'/contract['reference']['path']).read_bytes())
    entry={'profile_id':profile,'model_name':name,'state':'APPROVED','bundle_id':bundle_id,'bundle_path':str(prepared/'bundle'),'contract':contract,'bundle_manifest':manifest,'execution':execution,
        'resident_memory_bytes':512*1024**2,'load_memory_bytes':load_memory_mib*1024**2,'device_memory_bytes':device_memory_mib*1024**2 if device.kind!='cpu' else 0,
        'performance':{'execution_id':eid,'load_ms':1,'interactive_p95_ms':1,'background_p95_ms':1,'samples':5},
        'certificate':{'version':1,'profile_id':profile,'bundle_id':bundle_id,'execution_id':eid,'fixtures_sha256':contract['reference']['sha256'],'status':'PASS',
            'evidence':{'maximum_absolute_error':0.,'minimum_cosine':1.,'maximum_norm_error':0.,'minimum_top_k_overlap':1.,'fixture_count':len(fixture.get('texts',fixture.get('cases',[]))),
                'engine':'direct_onnx_against_numpy' if contract['task']=='onnx_tensor' else 'direct_onnx_against_transformers_5.5.0' if fixture['baseline'].get('transformers')=='5.5.0' else 'direct_onnx_against_fastembed_0.7.4'}}}
    validate_entry(entry)
    # Temporary optimistic fields never leave private staging. The worker verifies
    # all artifact bytes and recomputes compatibility before it announces readiness.
    with tempfile.TemporaryDirectory(prefix='si-evaluate-') as path:
        performance,evidence,details=asyncio.run(evaluate(entry,Path(path)))
    entry['performance']={'execution_id':eid,**performance,'shapes':details['shape_measurements']};entry['certificate']['evidence']=evidence;validate_entry(entry)
    body={'version':1,'entry':entry};body['approval_digest']=digest('approval-proposal',body)
    proposal.parent.mkdir(parents=True,exist_ok=True)
    with proposal.open('xb') as stream:stream.write(canonical(body))
    with proposal.with_suffix('.evidence.json').open('xb') as stream:stream.write(canonical(details))
    return {'proposal':str(proposal),'approval_digest':body['approval_digest'],'profile_id':profile,'execution_id':eid,'performance':performance,'compatibility':evidence,**details}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('prepared');parser.add_argument('name');parser.add_argument('proposal')
    parser.add_argument('--provider',choices=['CPUExecutionProvider','CUDAExecutionProvider','OpenVINOExecutionProvider'],default='CPUExecutionProvider')
    parser.add_argument('--load-memory-mib',type=int,default=8192);parser.add_argument('--device-memory-mib',type=int,default=8192);parser.add_argument('--cpu-graph-fallback',choices=['allow','deny'],default='allow')
    args=parser.parse_args();print(canonical(certify(args.prepared,args.name,args.provider,args.proposal,load_memory_mib=args.load_memory_mib,device_memory_mib=args.device_memory_mib,cpu_graph_fallback=args.cpu_graph_fallback)).decode())

if __name__=='__main__':main()

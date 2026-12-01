"""Assemble a pinned package and compare ONNX against independent fixtures.

Operator utility. No package is approved merely because it can load a graph.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np
from ..registry import digest,hash_file
from ..hardware import discover
from ..protocol import Fault
from .source_receipt import verify_receipt,CONFIG_FILES
from .catalogue import atomic_json
from .execution import implementation,check_model
from .pipelines import create
from .media import Context

from .recipes import RECIPES


def assemble(kind,task,acquired,artifacts,export_override=None):
    import fcntl
    root=Path(artifacts);root.mkdir(parents=True,exist_ok=True,mode=0o700)
    descriptor=os.open(root/(kind+'-'+task+'.lock'),os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
    with os.fdopen(descriptor,'a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _assemble(kind,task,acquired,artifacts,export_override)


def _assemble(kind,task,acquired,artifacts,export_override=None):
    recipe=RECIPES[kind]
    if task not in recipe['tasks']:raise Fault('UNSUPPORTED_OPTION','Task is not supported by the selected recipe')
    source=Path(acquired)/recipe['source'].replace('/','--')
    exported=Path(export_override) if export_override else Path(acquired)/recipe['export'].replace('/','--')
    source_receipt=verify_receipt(source);export_receipt=verify_receipt(exported)
    processor=[f for f in source_receipt['files'] if f['path'] in CONFIG_FILES and f['path'] not in ('README.md','LICENSE')]
    contract={'version':2,'task':task,
              'recipe':recipe['recipe'],'settings':recipe['settings'],'processor_assets':processor,
              'source_networks':[f for f in source_receipt['files'] if f['path'].endswith('.safetensors')]}
    model_id=digest('natural-model-v1',contract)
    target=Path(artifacts)/model_id.split(':')[1];target.mkdir(parents=True,exist_ok=True)
    manifest=[]
    for root,records in ((source,processor),(exported,[f for f in export_receipt['files'] if f['path'].startswith('onnx/')])):
        for record in records:
            path=target/record['path'];path.parent.mkdir(parents=True,exist_ok=True)
            if not path.exists():
                # Reflinks preserve an independently sealed package without
                # duplicating tens of gigabytes on supporting filesystems.
                import subprocess
                temporary=path.with_name(path.name+'.partial')
                subprocess.run(['/usr/bin/cp','--reflink=auto','--',str(root/record['path']),str(temporary)],check=True)
                if hash_file(temporary)!=record['sha256']:raise Fault('PROFILE_MISMATCH','Staged package copy failed verification')
                temporary.chmod(0o444);os.replace(temporary,path)
            if hash_file(path)!=record['sha256']:raise Fault('PROFILE_MISMATCH','Staged package has conflicting bytes')
            manifest.append(record)
    manifest=sorted(manifest,key=lambda f:f['path'])
    networks=recipe['networks']
    if kind=='whisper' and (target/'onnx/decoder_cached.onnx').exists():
        networks={'encoder':'onnx/encoder_model.onnx','decoder_prefill':'onnx/decoder_prefill.onnx','decoder_cached':'onnx/decoder_cached.onnx'}
    return {'model_id':model_id,'state':'APPROVED','task':task,'source':{'repository':source_receipt['repository'],'revision':source_receipt['revision']},'recipe':recipe['recipe'],'contract':contract,
            'artifact_path':str(target.resolve()),'artifact_manifest':manifest,'artifact_id':digest('natural-artifact-v1',manifest),
            'vector_space_id':digest('natural-vector-space-v1',contract) if task=='embedding' else None,
            'networks':networks,'export_provenance':{'repository':export_receipt['repository'],'revision':export_receipt['revision'],'exporter':export_receipt.get('exporter')},'variants':[]}


def execution_for(model,device,build):
    execution={'version':1,'model_id':model['model_id'],'artifact_id':model['artifact_id'],'implementation':build,
               'provider':device.provider,'provider_options':{'device_id':device.index,'use_tf32':0} if device.kind=='gpu' else {},
               'device':{'id':device.id,'type':device.kind,'model':device.model,'driver':device.driver},
               'precision':'fp32','cpu_graph_fallback':'allow' if device.kind=='gpu' else 'deny','graph_optimization':'ORT_ENABLE_ALL',
               'intra_op_threads':2,'inter_op_threads':1}
    execution['execution_id']=digest('natural-execution-v1',execution)
    return execution


def compare(pipeline,kind,reference,fixtures):
    cases=reference['cases'];errors=[];latencies=[];quality=[];timestamp_errors=[]
    if kind in ('siglip2', 'siglip2-pillow'):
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
    elif kind.startswith('qwen-'):
        from .compare_qwen import compare as compare_qwen
        return compare_qwen(pipeline,reference,fixtures)
    else:
        import soundfile as sf
        for case in cases:
            samples,sr=sf.read(Path(fixtures)/case['audio'],dtype='float32')
            actual=pipeline.features(samples,sampling_rate=sr,return_tensors='np')['input_features']
            feature_error=float(np.max(np.abs(actual-np.asarray(case['features'],dtype=np.float32))));errors.append(feature_error)
            if feature_error>1e-4:raise Fault('VALIDATION_FAILED','Audio features differ from source processor')
            pipeline.context=Context(time.monotonic()+600)
            start=time.monotonic();tokens,language=pipeline.decode_window(samples,case.get('language'),case.get('timestamps',False));latencies.append((time.monotonic()-start)*1000)
            text=pipeline.tokenizer.decode(tokens,skip_special_tokens=True)
            if text.strip()!=case['text'].strip():
                raise Fault('VALIDATION_FAILED','Greedy transcript differs from original checkpoint')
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
            'effective_placement':placement,'inference_ms':float(np.percentile(latencies,95)),'speech_quality':quality,'maximum_timestamp_error_seconds':max(timestamp_errors,default=0)}


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('kind',choices=list(RECIPES));p.add_argument('--task',required=True)
    p.add_argument('--acquired',required=True);p.add_argument('--artifacts',required=True);p.add_argument('--reference',required=True);p.add_argument('--fixtures',required=True)
    p.add_argument('--device',choices=['cpu','gpu'],required=True);p.add_argument('--output',required=True)
    p.add_argument('--exported')
    args=p.parse_args(argv)
    model=assemble(args.kind,args.task,args.acquired,args.artifacts,args.exported)
    from .onnx_assets import validate as validate_network_assets
    validate_network_assets(model)
    devices=[d for d in discover() if d.kind==args.device and d.accessible]
    if len(devices)!=1:raise Fault('BACKEND_UNAVAILABLE','Select one available physical device for certification')
    start=time.monotonic();check_model(model);artifact_ms=(time.monotonic()-start)*1000
    start=time.monotonic();build=implementation(model['recipe'],evidence_directory=Path(args.output).parent/'runtime-manifests');runtime_ms=(time.monotonic()-start)*1000
    execution=execution_for(model,devices[0],build)
    start=time.monotonic();pipeline=create(model,execution);session_ms=(time.monotonic()-start)*1000
    load_ms=artifact_ms+runtime_ms+session_ms
    evidence=compare(pipeline,args.kind,json.loads(Path(args.reference).read_text()),args.fixtures)
    recipe=RECIPES[args.kind]
    variant={'execution':execution,'certified':True,'memory_bytes':recipe['memory_bytes'],
        'device_memory_bytes':recipe['device_memory_bytes'] if args.device=='gpu' else 0,
        'cpu_graph_nodes':sum(p['cpu_graph_nodes'] or 0 for p in evidence['effective_placement'].values()),
        'performance':{'load_ms':load_ms,'inference_ms':evidence['inference_ms'],'load_components_ms':{'artifact_verification':artifact_ms,'runtime_verification':runtime_ms,'networks_and_processor':session_ms},'workload':{'task':model['task'],'kind':args.kind,'cases':evidence['cases']},'cache_state':'OS_page_cache_uncontrolled'},
        'evidence':evidence,'reference_sha256':hash_file(args.reference)}
    output=Path(args.output)
    import fcntl
    output.parent.mkdir(parents=True,exist_ok=True)
    descriptor=os.open(output.with_suffix('.lock'),os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
    with os.fdopen(descriptor,'a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if output.exists():
            previous=json.loads(output.read_text())
            if previous['model_id']!=model['model_id'] or previous['artifact_id']!=model['artifact_id']:raise Fault('PROFILE_MISMATCH','Prepared output belongs to different model')
            model['variants']=previous['variants']
        old=next((v for v in model['variants'] if v['execution']['execution_id']==execution['execution_id']),None)
        if old:
            keys=('performance','evidence','reference_sha256')
            certificate={key:old[key] for key in keys}
            if certificate!={key:variant[key] for key in keys}:
                variant['certification_history']=(old.get('certification_history',[])+[certificate])[-32:]
            elif old.get('certification_history'):variant['certification_history']=old['certification_history']
        model['variants']=[v for v in model['variants'] if v['execution']['execution_id']!=execution['execution_id']]+[variant]
        atomic_json(output,model)
    print(json.dumps({'certified':True,'task':model['task'],'device':args.device,'model_id':model['model_id'],'cases':evidence['cases'],'maximum_absolute_error':evidence['maximum_absolute_error']}),flush=True)


if __name__=='__main__':main()

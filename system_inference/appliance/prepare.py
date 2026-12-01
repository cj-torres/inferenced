"""Assemble a pinned package and compare ONNX against independent fixtures.

Operator utility. No package is approved merely because it can load a graph.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import time
from ..registry import digest,hash_file
from ..hardware import discover
from ..protocol import Fault
from .source_receipt import verify_receipt,CONFIG_FILES
from .catalogue import atomic_json
from .execution import implementation,check_model
from .recipes import RECIPES
from . import text_encoders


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
    if not export_override and not recipe['export']:
        raise Fault('NEEDS_EXPORT', 'Supply the local ONNX export for this recipe')
    exported=Path(export_override) if export_override else Path(acquired)/recipe['export'].replace('/','--')
    source_receipt=verify_receipt(source);export_receipt=verify_receipt(exported)
    processor_files=CONFIG_FILES
    weights=[f for f in source_receipt['files'] if f['path'].endswith('.safetensors')]
    if kind in text_encoders.KINDS:
        processor_files=text_encoders.PROCESSOR_FILES
        assets={f['path']: f for f in source_receipt['files']}
        if not set(processor_files).issubset(assets) or [f['path'] for f in weights] != ['model.safetensors']:
            raise Fault('NEEDS_ADAPTER', 'Incomplete sentence-transformer source receipt')
        if (any(export_receipt[key] != source_receipt[key] for key in ('repository', 'revision'))
                or (export_receipt.get('exporter') or {}).get('recipe') != kind + '.fp32.v1'
                or [f['path'] for f in export_receipt['files']] != ['onnx/model.onnx']):
            raise Fault('PROFILE_MISMATCH', 'ONNX export receipt differs from the selected encoder source or recipe')
        if kind != text_encoders.encoder_kind(json.loads((source/'config.json').read_text())):
            raise Fault('NEEDS_ADAPTER','The requested embedding recipe differs from the source encoder')
        text_encoders.check_layout(kind, *(json.loads((source/path).read_text()) for path in text_encoders.LAYOUT_FILES))
        text_encoders.check_weights(kind, assets['model.safetensors']['sha256'])
    processor=[f for f in source_receipt['files'] if f['path'] in processor_files and f['path'] not in ('README.md','LICENSE')]
    if kind in text_encoders.KINDS:
        processor.sort(key=lambda f: f['path'])
    contract={'version':2,'task':task,
              'recipe':recipe['recipe'],'settings':recipe['settings'],'processor_assets':processor,
              'source_networks':weights}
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


def compare(pipeline, kind, reference, fixtures):
    from .recipe_modules import stage

    return stage(RECIPES[kind]['recipe'], 'compare').compare(pipeline, kind, reference, fixtures)


def main(argv=None):
    from .pipelines import create

    p=argparse.ArgumentParser();p.add_argument('kind',choices=list(RECIPES));p.add_argument('--task',required=True)
    p.add_argument('--acquired',required=True);p.add_argument('--artifacts',required=True);p.add_argument('--reference',required=True);p.add_argument('--fixtures',help='Override the fixtures packaged for this model class')
    p.add_argument('--device',choices=['cpu','gpu'],required=True);p.add_argument('--output',required=True)
    p.add_argument('--exported')
    args=p.parse_args(argv)
    if args.device not in RECIPES[args.kind].get('targets', ('cpu','gpu')):
        p.error('This recipe does not support the requested execution device')
    if args.fixtures is None and args.kind != 'whisper' and args.kind not in text_encoders.KINDS:
        p.error('--fixtures is required for this model class')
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

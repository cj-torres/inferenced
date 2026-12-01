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
from . import florence, clap, ctc_asr, visual_models
from ..protocol import Fault
from .source_receipt import verify_receipt,CONFIG_FILES
from .catalogue import atomic_json
from .execution import implementation,check_model
from .recipes import RECIPES
from . import whisper_models
from . import text_rerankers
from . import causal_lm, masked_lm, text_encoders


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
    if kind in visual_models.PROFILES:
        processor_files = visual_models.processor_files(kind)
        assets = {f['path']: f for f in source_receipt['files']}
        visual_models.check(kind, {name:f['sha256'] for name,f in assets.items()})
        weights = [assets[visual_models.PROFILES[kind]['weight']]]
        graph_files = {'onnx/image.onnx','onnx/image.weights'}
        if kind in visual_models.CLIP_KINDS:
            graph_files.update({'onnx/text.onnx','onnx/text.weights'})
        if (any(export_receipt[k] != source_receipt[k] for k in ('repository','revision'))
                or (export_receipt.get('exporter') or {}).get('recipe') != kind + '.fp32.v1'
                or {f['path'] for f in export_receipt['files']} != graph_files):
            raise Fault('PROFILE_MISMATCH', 'CLIP export differs from the reviewed checkpoint or graph manifest')
    if kind in whisper_models.PINNED:
        processor_files = whisper_models.processor_files(kind)
        weights = [f for f in source_receipt['files'] if f['path'] == whisper_models.weight_file(kind)]
        if whisper_models.kind_for(json.loads((source/'config.json').read_text())) != kind:
            raise Fault('NEEDS_ADAPTER', 'Whisper source differs from the requested checkpoint')
        whisper_models.check_files(kind, {f['path']:f['sha256'] for f in source_receipt['files']})
        if (any(export_receipt[k] != source_receipt[k] for k in ('repository','revision'))
                or (export_receipt.get('exporter') or {}).get('recipe') != 'whisper.fp32.v1'):
            raise Fault('PROFILE_MISMATCH', 'Whisper export receipt differs from the acquired source')
    if kind in text_rerankers.KINDS:
        processor_files = text_rerankers.PROCESSOR_FILES[kind]
        text_rerankers.verify_source(kind, json.loads((source/'config.json').read_text()),
                                     {f['path']:f for f in source_receipt['files']})
        if (any(export_receipt[key] != source_receipt[key] for key in ('repository','revision'))
                or (export_receipt.get('exporter') or {}).get('recipe') != kind + '.fp32.v1'
                or {f['path'] for f in export_receipt['files']} != {'onnx/model.onnx','onnx/parameters.bin'}):
            raise Fault('PROFILE_MISMATCH', 'ONNX export receipt differs from the acquired reranker or recipe')
    if kind in text_encoders.KINDS:
        processor_files=text_encoders.processor_files(kind)
        assets={f['path']: f for f in source_receipt['files']}
        text_encoders.check_assets(kind, {name: row['sha256'] for name, row in assets.items()})
        weight = text_encoders.weight_file(kind)
        if (not set(processor_files).issubset(assets) or (weight and weight not in assets)
                or (kind not in text_encoders.PROFILES and [f['path'] for f in weights] != ['model.safetensors'])):
            raise Fault('NEEDS_ADAPTER', 'Incomplete sentence-transformer source receipt')
        weights = [assets[weight]] if weight else [assets[name] for name in text_encoders.published_graphs(kind)]
        export_files = (text_encoders.published_graphs(kind)
                        or text_encoders.PROFILES.get(kind, {}).get('export_files', ['onnx/model.onnx']))
        if (any(export_receipt[key] != source_receipt[key] for key in ('repository', 'revision'))
                or (export_receipt.get('exporter') or {}).get('recipe') != kind + '.fp32.v1'
                or sorted(f['path'] for f in export_receipt['files']) != sorted(export_files)):
            raise Fault('PROFILE_MISMATCH', 'ONNX export receipt differs from the selected encoder source or recipe')
        for record in export_receipt['files']:
            if text_encoders.published_graphs(kind) and record['sha256'] != text_encoders.published_graphs(kind)[record['path']]:
                raise Fault('PROFILE_MISMATCH', 'Sealed model graph differs from the reviewed upstream ONNX graph')
        if kind != text_encoders.encoder_kind(json.loads((source/'config.json').read_text()), recipe['recipe']):
            raise Fault('NEEDS_ADAPTER','The requested embedding recipe differs from the source encoder')
        text_encoders.check_layout(kind, *(json.loads((source/path).read_text()) for path in text_encoders.layout_files(kind)))
        if weight:
            text_encoders.check_weights(kind, assets[weight]['sha256'])
    if kind in ctc_asr.PROFILES:
        processor_files = ctc_asr.PROCESSOR_FILES
        ctc_asr.check_files(kind, {f['path']: f['sha256'] for f in source_receipt['files']})
        weights = [f for f in source_receipt['files'] if f['path'] == 'pytorch_model.bin']
        if (any(source_receipt[k] != export_receipt[k] for k in ('repository','revision'))
                or (export_receipt.get('exporter') or {}).get('recipe') != kind + '.fp32.v1'
                or {f['path'] for f in export_receipt['files']} != {'onnx/model.onnx','onnx/weights.bin'}):
            raise Fault('PROFILE_MISMATCH', 'The CTC export differs from its reviewed source or graph')
    if kind in (florence.KIND, clap.KIND):
        profile = florence if kind == florence.KIND else clap
        processor_files = profile.PROCESSOR_FILES
        profile.check_files({f['path']: f['sha256'] for f in source_receipt['files']})
        if (any(source_receipt[key] != export_receipt[key] for key in ('repository','revision'))
                or (export_receipt.get('exporter') or {}).get('recipe') != kind + '.fp32.v1'
                or {f['path'] for f in export_receipt['files']} != profile.EXPORT_FILES):
            raise Fault('PROFILE_MISMATCH', f'{kind} export differs from its reviewed source or graph files')
    if kind in masked_lm.CHECKPOINTS:
        processor_files = masked_lm.processor_files(kind)
        weights = [f for f in source_receipt['files'] if f['path'] == masked_lm.weight_file(kind)]
        masked_lm.check_files(kind, {f['path']: f['sha256'] for f in source_receipt['files']})
        if (any(source_receipt[key] != export_receipt[key] for key in ('repository','revision'))
                or (export_receipt.get('exporter') or {}).get('recipe') != kind + '.fp32.v1'
                or sorted(f['path'] for f in export_receipt['files']) != ['onnx/model.onnx','onnx/weights.bin']):
            raise Fault('PROFILE_MISMATCH', 'Masked language export does not match the reviewed source or graph')
    if kind in causal_lm.PROFILES:
        assets = causal_lm.PROFILES[kind].assets
        causal_lm.check_files(kind, {f['path']:f['sha256'] for f in source_receipt['files']})
        processor_files = [p for p in assets if not causal_lm.is_network(p)]
        weights = sorted((f for f in source_receipt['files'] if causal_lm.is_network(f['path'])), key=lambda f:f['path'])
        exported_files = {f['path']:f['sha256'] for f in export_receipt['files']}
        expected = {'onnx/model.onnx','onnx/tokenizer.json'}
        if kind == causal_lm.T5:
            expected = {*recipe['networks'].values(), 'onnx/tokenizer.json'}
            if any(exported_files.get(path) != assets[path] for path in recipe['networks'].values()):
                raise Fault('PROFILE_MISMATCH', 'Prepared T5 graph differs from the reviewed upstream graph')
        elif kind != 'gpt2-greedy':
            expected.add('onnx/weights.bin')
        if (any(source_receipt[key] != export_receipt[key] for key in ('repository','revision'))
                or (export_receipt.get('exporter') or {}).get('recipe') != kind + '.fp32.v1'
                or set(exported_files) != expected
                or (kind == 'gpt2-greedy' and exported_files['onnx/model.onnx'] != assets['onnx/decoder_model.onnx'])):
            raise Fault('PROFILE_MISMATCH','Causal decoder export does not match its reviewed source')
    processor=[f for f in source_receipt['files'] if f['path'] in processor_files and f['path'] not in ('README.md','LICENSE')]
    if kind in (florence.KIND, clap.KIND, *ctc_asr.PROFILES, *visual_models.PROFILES, *causal_lm.PROFILES, *masked_lm.CHECKPOINTS) or kind in (*text_encoders.KINDS, *text_rerankers.KINDS):
        processor.sort(key=lambda f: f['path'])
    contract={'version':2,'task':task,
              'recipe':recipe['recipe'],'settings':recipe['settings'],'processor_assets':processor,
              'source_networks':weights}
    if kind == 'vit-imagenet':
        config = json.loads((source/'config.json').read_text())
        contract['settings'] = {**contract['settings'], 'class_labels':visual_models.imagenet_labels(config)}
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
    from .graph_contracts import certified_graphs

    p=argparse.ArgumentParser();p.add_argument('kind',choices=list(RECIPES));p.add_argument('--task',required=True)
    p.add_argument('--acquired',required=True);p.add_argument('--artifacts',required=True);p.add_argument('--reference',required=True);p.add_argument('--fixtures',help='Override the fixtures packaged for this model class')
    p.add_argument('--device',choices=['cpu','gpu'],required=True);p.add_argument('--output',required=True)
    p.add_argument('--exported')
    args=p.parse_args(argv)
    if args.device not in RECIPES[args.kind].get('targets', ('cpu','gpu')):
        p.error('This recipe does not support the requested execution device')
    if args.fixtures is None and args.kind not in (florence.KIND, clap.KIND, *ctc_asr.PROFILES, *causal_lm.PROFILES, *masked_lm.CHECKPOINTS) and args.kind not in whisper_models.KINDS and args.kind not in (*text_encoders.KINDS, *text_rerankers.KINDS):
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
    pipeline.qualification_shapes = {}
    evidence=compare(pipeline,args.kind,json.loads(Path(args.reference).read_text()),args.fixtures)
    evidence['tensor_graphs'] = certified_graphs(model, pipeline)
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

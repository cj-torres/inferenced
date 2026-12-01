"""Offline content-based recipe planning, executed in a bounded worker."""
import argparse,json
from pathlib import Path
from .common import read,atomic_json,Fault,identity
from ..recipes import RECIPES
from ..source_receipt import CONFIG_FILES
from .. import text_encoders
from ...registry import hash_file


def plan(doc,available,request):
    files=doc['files'];main=doc['sources'][0]['source_key'];files=[f for f in files if f['source_key']==main]
    bypath={f['path']:f for f in files}
    def required(paths,roles):
        return [{**bypath[p],'roles':roles} for p in paths if p in bypath and bypath[p]['file_id'] not in available]
    if 'config.json' not in bypath:raise Fault('NEEDS_INPUT','Source requires config.json or an explicitly supported portable model.json')
    need=required(['config.json'],'metadata')
    if need:return {'status':'NEEDS_ASSETS','required_assets':need}
    config=read(available[bypath['config.json']['file_id']],32*1024**2)
    typ=config.get('model_type');task=request.get('task')
    if typ in ('siglip','siglip2'):
        kind = 'siglip2' if request.get('recipe_id') == 'siglip2.v1' else 'siglip2-pillow'
    elif typ=='bert':
        kind = text_encoders.encoder_kind(config)
        if not set((*text_encoders.PROCESSOR_FILES, 'model.safetensors')).issubset(bypath):
            raise Fault('NEEDS_ADAPTER','This BERT inventory lacks the reviewed sentence-transformer assets')
        need = required(text_encoders.LAYOUT_FILES, ['metadata'])
        if need:
            return {'status':'NEEDS_ASSETS', 'required_assets':need}
        layout = [read(available[bypath[path]['file_id']], 1024**2) for path in text_encoders.LAYOUT_FILES]
        text_encoders.check_layout(kind, *layout)
    elif typ=='whisper':kind='whisper'
    elif typ=='qwen3_vl':
        if task not in ('embedding','generation'):return {'status':'NEEDS_INPUT','required_fields':{'task':{'type':'string','enum':['embedding','generation']}}}
        kind='qwen-embedding' if task=='embedding' else 'qwen-generation'
    elif typ=='qwen3_asr':raise Fault('NEEDS_EXPORT','Qwen3-ASR requires an exporter for data-dependent audio lengths and cached decoding')
    else:raise Fault('NEEDS_ADAPTER','No installed recipe for model_type '+str(typ)[:80])
    spec=RECIPES[kind]
    if 'targets' in spec:
        requested = set(request['targets'])
        supported = set(spec['targets'])
        if not requested & supported or (request['require_all_targets'] and requested - supported):
            raise Fault('UNSUPPORTED_OPTION', 'The text embedding recipe supports CPU execution only')
    if request.get('recipe_id',spec['recipe'])!=spec['recipe']:raise Fault('NEEDS_ADAPTER','Requested recipe does not match staged architecture')
    if task is None:
        if len(spec['tasks'])>1:return {'status':'NEEDS_INPUT','required_fields':{'task':{'type':'string','enum':spec['tasks']}}}
        task=spec['tasks'][0]
    if task not in spec['tasks']:raise Fault('NEEDS_INPUT','Requested task does not match the installed recipe')
    if request.get('overrides') or request.get('components'):raise Fault('NEEDS_ADAPTER','This matched recipe does not yet certify processor substitutions or semantic overrides')
    paths=sorted(p for p in bypath if p in CONFIG_FILES and p not in ('README.md','LICENSE'))
    if kind in text_encoders.KINDS:
        paths=sorted(text_encoders.PROCESSOR_FILES)
    index='model.safetensors.index.json'
    if index in bypath and kind in text_encoders.KINDS:
        raise Fault('NEEDS_ADAPTER','The reviewed embedding checkpoints require one safetensors file')
    if index in bypath:paths.append(index)
    need=required(paths,['processor','metadata'])
    if need:return {'status':'NEEDS_ASSETS','required_assets':need,'kind':kind,'task':task}
    if index in bypath:
        mapping=read(available[bypath[index]['file_id']],32*1024**2).get('weight_map',{})
        if not isinstance(mapping,dict) or not mapping:raise Fault('NEEDS_INPUT','Invalid safetensors shard index')
        weights=sorted(set(mapping.values()))
    elif 'model.safetensors' in bypath:weights=['model.safetensors']
    else:raise Fault('NEEDS_ASSETS','No supported safetensors weight set in the pinned inventory')
    if any(p not in bypath for p in weights):raise Fault('NEEDS_INPUT','A shard required by the weight index is absent')
    need=required(weights,['reference-network'])
    if need:return {'status':'NEEDS_ASSETS','required_assets':need,'kind':kind,'task':task}
    if kind in text_encoders.KINDS:
        text_encoders.check_weights(kind, hash_file(available[bypath['model.safetensors']['file_id']]))
    selected=sorted(set(paths+weights))
    return {'status':'READY','kind':kind,'recipe':spec['recipe'],'task':task,'files':[bypath[p] for p in selected],
            'settings':spec['settings'],'targets':request['targets'],'require_all_targets':request['require_all_targets'],
            'resource_estimate':{'worker_memory_bytes':spec.get('preparation_memory_bytes', (18 if kind.startswith('qwen-') else 14)*1024**3),'gpu_memory_bytes':spec['device_memory_bytes'],'additional_disk_bytes':sum(bypath[p]['encoded_bytes'] for p in selected)*4},
            'origins':{'task':'override' if request.get('task') else 'recipe','settings':'installed_recipe','architecture':'staged_config'}}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--request',required=True);parser.add_argument('--output',required=True);args=parser.parse_args()
    try:
        data=read(args.request);result=plan(data['source'],data['available'],data['request'])
    except Fault as error:result={'error':error.public()}
    atomic_json(args.output,result)
if __name__=='__main__':main()

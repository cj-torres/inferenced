"""Offline content-based recipe planning, executed in a bounded worker."""
import argparse,json
from pathlib import Path
from .common import read,atomic_json,Fault,identity
from .. import florence, clap, ctc_asr, visual_models
from .. import whisper_models
from .. import text_rerankers
from ..recipes import RECIPES
from ..source_receipt import CONFIG_FILES
from .. import causal_lm, masked_lm, text_encoders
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
    if config.get('architectures') in causal_lm.ARCHITECTURES and text_encoders.known_profile(config, request.get('recipe_id')) is None:
        kind=causal_lm.match(config, hash_file(available[bypath['config.json']['file_id']]))
        if not set(causal_lm.PROFILES[kind].assets).issubset(bypath) or 'model.safetensors.index.json' in bypath:
            raise Fault('NEEDS_ADAPTER','Causal decoder source lacks the reviewed tokenizer, graph or weights')
    elif typ == 'deberta-v2' or config.get('architectures') in masked_lm.ARCHITECTURES:
        kind = masked_lm.match(config, hash_file(available[bypath['config.json']['file_id']]))
        if not set(masked_lm.CHECKPOINTS[kind].assets).issubset(bypath):
            raise Fault('NEEDS_ADAPTER', 'Masked language source lacks its reviewed tokenizer or checkpoint weights')
    elif typ == 'wav2vec2':
        kind = ctc_asr.match(config, hash_file(available[bypath['config.json']['file_id']]))
        if not set(ctc_asr.PROFILES[kind]['assets']).issubset(bypath) or 'model.safetensors.index.json' in bypath:
            raise Fault('NEEDS_ADAPTER', 'Missing reviewed CTC acoustic model or processor assets')
    elif typ == 'florence2':
        kind = florence.KIND
        if (config.get('architectures') != ['Florence2ForConditionalGeneration'] or not set(florence.ASSETS).issubset(bypath)
                or 'model.safetensors.index.json' in bypath
                or hash_file(available[bypath['config.json']['file_id']]) != florence.ASSETS['config.json']):
            raise Fault('NEEDS_ADAPTER', 'Unknown Florence image captioning checkpoint')
    elif typ == 'clap':
        kind = clap.KIND
        if (config.get('architectures') != ['ClapModel'] or not set(clap.ASSETS).issubset(bypath)
                or 'model.safetensors.index.json' in bypath
                or hash_file(available[bypath['config.json']['file_id']]) != clap.ASSETS['config.json']):
            raise Fault('NEEDS_ADAPTER', 'Unknown CLAP audio/text checkpoint')
    elif typ in ('clip','dinov2','vit'):
        kind = visual_models.match(config)
        if not set((*visual_models.processor_files(kind),visual_models.PROFILES[kind]['weight'])).issubset(bypath):
            raise Fault('NEEDS_INPUT', 'Reviewed CLIP processor or source weights missing')
    elif typ in ('siglip','siglip2'):
        kind = 'siglip2' if request.get('recipe_id') == 'siglip2.v1' else 'siglip2-pillow'
    elif config.get('architectures') in (['BertForSequenceClassification'], ['XLMRobertaForSequenceClassification']):
        kind = text_rerankers.match(config)
        if not set((*text_rerankers.PROCESSOR_FILES[kind], 'model.safetensors')).issubset(bypath):
            raise Fault('NEEDS_INPUT', 'The reranker source lacks its tokenizer or checkpoint')
    elif typ in ('bert', 'xlm-roberta', 'mpnet', 'modernbert', 'gte', 'nomic_bert', 'qwen3'):
        kind = text_encoders.encoder_kind(config, request.get('recipe_id'))
        encoder_assets = set(text_encoders.processor_files(kind)) | set(text_encoders.published_graphs(kind))
        weight = text_encoders.weight_file(kind)
        if weight:
            encoder_assets.add(weight)
        if not encoder_assets.issubset(bypath):
            raise Fault('NEEDS_ADAPTER','This inventory lacks the reviewed sentence-transformer assets')
        need = required(text_encoders.layout_files(kind), ['metadata'])
        if need:
            return {'status':'NEEDS_ASSETS', 'required_assets':need}
        layout = [read(available[bypath[path]['file_id']], 1024**2) for path in text_encoders.layout_files(kind)]
        text_encoders.check_layout(kind, *layout)
    elif typ == 'whisper' or (typ is None and 'lang_ids' in config and 'model.bin' in bypath):
        kind = whisper_models.kind_for(config)
        if kind in whisper_models.PINNED and (
                not set((*whisper_models.processor_files(kind),whisper_models.weight_file(kind))).issubset(bypath) or 'model.safetensors.index.json' in bypath):
            raise Fault('NEEDS_INPUT', 'The reviewed Whisper source requires its original tokenizer, processor and checkpoint')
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
            raise Fault('UNSUPPORTED_OPTION', 'This recipe supports CPU execution only')
    if request.get('recipe_id',spec['recipe'])!=spec['recipe']:raise Fault('NEEDS_ADAPTER','Requested recipe does not match staged architecture')
    if task is None:
        if len(spec['tasks'])>1:return {'status':'NEEDS_INPUT','required_fields':{'task':{'type':'string','enum':spec['tasks']}}}
        task=spec['tasks'][0]
    if task not in spec['tasks']:raise Fault('NEEDS_INPUT','Requested task does not match the installed recipe')
    if request.get('overrides') or request.get('components'):raise Fault('NEEDS_ADAPTER','This matched recipe does not yet certify processor substitutions or semantic overrides')
    paths=sorted(p for p in bypath if p in CONFIG_FILES and p not in ('README.md','LICENSE'))
    if kind in text_encoders.KINDS:
        paths=sorted(text_encoders.processor_files(kind))
    if kind in text_rerankers.KINDS:
        paths = sorted(text_rerankers.PROCESSOR_FILES[kind])
        if 'model.safetensors.index.json' in bypath:
            raise Fault('NEEDS_ADAPTER', 'The reviewed reranker requires one safetensors checkpoint')
    if kind in ctc_asr.PROFILES:
        paths = list(ctc_asr.PROCESSOR_FILES)
    if kind == florence.KIND:
        paths = list(florence.PROCESSOR_FILES)
    if kind == clap.KIND:
        paths = list(clap.PROCESSOR_FILES)
    if kind in masked_lm.CHECKPOINTS:
        paths = list(masked_lm.processor_files(kind))
        if 'model.safetensors.index.json' in bypath:
            raise Fault('NEEDS_ADAPTER', 'Masked language recipe expects one checkpoint weight file')
    if kind in whisper_models.PINNED:
        paths = list(whisper_models.processor_files(kind))
    if kind in causal_lm.PROFILES:
        paths = [p for p in causal_lm.PROFILES[kind].assets if not causal_lm.is_network(p)]
    if kind in visual_models.PROFILES:
        paths = list(visual_models.processor_files(kind))
        if 'model.safetensors.index.json' in bypath:
            raise Fault('NEEDS_ADAPTER', 'Reviewed CLIP checkpoint expects one weights file')
    index='model.safetensors.index.json'
    if index in bypath and kind in text_encoders.KINDS:
        raise Fault('NEEDS_ADAPTER','The reviewed embedding checkpoints require one safetensors file')
    if index in bypath:paths.append(index)
    need=required(paths,['processor','metadata'])
    if need:return {'status':'NEEDS_ASSETS','required_assets':need,'kind':kind,'task':task}
    if kind in text_rerankers.KINDS:
        text_rerankers.check_processor(kind, {p:hash_file(available[bypath[p]['file_id']]) for p in paths})
    if kind in causal_lm.PROFILES:
        weights = [p for p in causal_lm.PROFILES[kind].assets if causal_lm.is_network(p)]
    elif kind in whisper_models.PINNED:
        weights = [whisper_models.weight_file(kind)]
    elif kind in visual_models.PROFILES:
        weights = [visual_models.PROFILES[kind]['weight']]
    elif kind in ctc_asr.PROFILES:
        weights = ['pytorch_model.bin']
    elif kind in masked_lm.CHECKPOINTS:
        weights = [masked_lm.weight_file(kind)]
    elif index in bypath:
        mapping=read(available[bypath[index]['file_id']],32*1024**2).get('weight_map',{})
        if not isinstance(mapping,dict) or not mapping:raise Fault('NEEDS_INPUT','Invalid safetensors shard index')
        weights=sorted(set(mapping.values()))
    elif kind in text_encoders.KINDS:
        weights = [weight] if weight else []
    elif 'model.safetensors' in bypath:weights=['model.safetensors']
    else:raise Fault('NEEDS_ASSETS','No supported safetensors weight set in the pinned inventory')
    if any(p not in bypath for p in weights):raise Fault('NEEDS_INPUT','A shard required by the weight index is absent')
    if kind in text_encoders.KINDS:
        weights.extend(text_encoders.published_graphs(kind))
    need=required(weights,['reference-network'])
    if need:return {'status':'NEEDS_ASSETS','required_assets':need,'kind':kind,'task':task}
    if kind in text_encoders.KINDS:
        if weight:
            text_encoders.check_weights(kind, hash_file(available[bypath[weight]['file_id']]))
        if kind in text_encoders.PROFILES:
            text_encoders.check_assets(kind, {name: hash_file(available[bypath[name]['file_id']])
                                              for name in [*paths, *text_encoders.published_graphs(kind)]})
    if kind in text_rerankers.KINDS:
        text_rerankers.check_weights(kind, hash_file(available[bypath['model.safetensors']['file_id']]))
    if kind in masked_lm.CHECKPOINTS:
        masked_lm.check_files(kind, {p: hash_file(available[bypath[p]['file_id']]) for p in masked_lm.CHECKPOINTS[kind].assets})
    if kind in whisper_models.PINNED:
        whisper_models.check_files(kind, {p:hash_file(available[bypath[p]['file_id']]) for p in [*paths,*weights]})
    if kind in causal_lm.PROFILES:
        causal_lm.check_files(kind, {p:hash_file(available[bypath[p]['file_id']]) for p in [*paths,*weights]})
    if kind in visual_models.PROFILES:
        visual_models.check(kind, {p:hash_file(available[bypath[p]['file_id']]) for p in [*paths,*weights]})
    if kind in ctc_asr.PROFILES:
        ctc_asr.check_files(kind, {p:hash_file(available[bypath[p]['file_id']]) for p in [*paths,*weights]})
    if kind == clap.KIND:
        clap.check_files({p:hash_file(available[bypath[p]['file_id']]) for p in [*paths,*weights]})
    if kind == florence.KIND:
        florence.check_files({p:hash_file(available[bypath[p]['file_id']]) for p in [*paths,*weights]})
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

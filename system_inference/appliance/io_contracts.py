"""Public, model-specific call contracts. No model loading or runtime imports."""
import copy,json
from pathlib import Path
from .recipes import SIGLIP_RECIPES
from .text_encoders import IDS as TEXT_ENCODERS

FORMATS={'text':['utf-8'],'image':['jpeg','png','webp-still'],'audio':['wav-pcm','flac','mp3','ogg-vorbis','ogg-opus','m4a-aac'],'video':['mp4-h264','mov-h264','webm-vp9']}

def obj(properties,required=None):
    return {'type':'object','properties':properties,'required':list(properties) if required is None else required,'additionalProperties':False}

def tensor_map(contract):
    result={}
    for name,tensor in contract.items():
        dims=[{'const':d} if isinstance(d,int) else {'type':'integer','minimum':d[0],'maximum':d[1]} for d in tensor['shape']]
        result[name]=obj({'dtype':{'const':tensor['dtype']},'shape':{'type':'array','prefixItems':dims,'minItems':len(dims),'maxItems':len(dims)},'values':{'type':'array','items':{'type':'integer' if tensor['dtype']=='int64' else 'number'},'maxItems':1048576}})
    return obj(result)

def describe_io(model):
    task=model['task'];recipe=model.get('recipe');contract=model['contract'];notes=[]
    if task=='tensor':
        return {'schema_version':1,'task':task,'inference_method':'tensor.submit','input_modalities':['tensor'],'file_types':{},'input_schema':tensor_map(contract['inputs']),'options_schema':obj({}),
                'output_schema':{'type':'object','properties':{'task':{'const':'tensor'},'outputs':tensor_map(contract['outputs']),'receipt':{'type':'object'}},'required':['task','outputs','receipt']},
                'constraints':['Each tensor values array is flat and must contain the product of its shape dimensions.'],'preprocessing':'Caller supplies typed tensors for this raw ONNX contract.'}
    schema=json.loads((Path(__file__).parent/'data/natural-request.schema.json').read_text())
    branch=next(x['then']['properties'] for x in schema['allOf'] if x['if']['properties']['task']['const']==task)
    input_schema=copy.deepcopy(branch['input']);input_schema['$defs']=copy.deepcopy(schema['$defs'])
    modalities=['text'] if 'legacy_profile_id' in model or recipe in TEXT_ENCODERS else {**{key: ['text', 'image'] for key in SIGLIP_RECIPES},'whisper.v1':['audio','video'],'qwen3vl.v1':['text','image','video']}.get(recipe,[])
    choices=[p for p in input_schema['$defs']['part']['oneOf'] if p['properties']['type']['const'] in modalities]
    for p in choices:
        if p['properties']['type']['const']=='video':p['properties']['use']={'const':'audio' if recipe=='whisper.v1' else 'visual'}
    input_schema['$defs']['part']['oneOf']=choices
    options=copy.deepcopy(branch.get('options',obj({})))
    if 'legacy_profile_id' in model or recipe in SIGLIP_RECIPES or recipe in TEXT_ENCODERS:
        # The task schemas keep item definitions inline; constrain all items.
        def constrain(value):
            if isinstance(value,dict):
                if value.get('type')=='object' and 'parts' in value.get('properties',{}):value['properties']['parts']['maxItems']=1
                for child in value.values():constrain(child)
            elif isinstance(value,list):
                for child in value:constrain(child)
        constrain(input_schema)
        notes.append('Exactly one part per item.')
    if recipe in SIGLIP_RECIPES and task=='scoring':notes.append('Compare image queries with text candidates, or text queries with image candidates; same-modality scoring is rejected.')
    if recipe in TEXT_ENCODERS:
        settings=contract['settings']
        options['properties']['purpose']['default']='query'
        notes.append(f"The tokenizer accepts empty strings and truncates on the right at {settings['max_input_tokens']} tokens including the query prefix and special tokens. The receipt reports truncation for each item.")
        if settings['query_prefix']:
            notes.append('Query-purpose inputs use a retrieval instruction. Document inputs are encoded without it.')
    if recipe=='whisper.v1':
        input_schema['properties']['items'].update(minItems=1,maxItems=1)
        notes.append('Exactly one audio item or one video item with use=audio.')
    if recipe=='qwen3vl.v1':
        notes.append('At most four image/video parts per request; video uses visual frames.')
        if task=='generation':
            options['properties']['temperature']={'const':0}
            options['properties']['max_new_tokens']['maximum']=contract['settings'].get('max_output_tokens',128)
    fields={'task':{'const':task},'receipt':{'type':'object'}}
    if task=='embedding':
        dim=contract['settings']['dimension'] if recipe in TEXT_ENCODERS else contract.get('dimension')
        row={'type':'array','items':{'type':'number'},'minItems':dim or 1,'maxItems':dim or 4096}
        fields.update(vectors={'type':'array','items':row,'minItems':1,'maxItems':32},dimension={'const':dim} if dim else {'type':'integer','minimum':1,'maximum':4096})
    elif task=='scoring':fields.update(scores={'type':'array','items':{'type':'number'},'minItems':1,'maxItems':128},higher_is_better={'type':'boolean'},meaning={'type':'string'})
    elif task=='transcription':fields.update(text={'type':'string'},languages={'type':'array','items':{'type':'string'}},truncated={'type':'boolean'})
    elif task=='generation':fields.update(text={'type':'string'},finish_reason={'enum':['stop','length']},usage={'type':'object','properties':{'input_tokens':{'type':'integer'},'output_tokens':{'type':'integer'}},'required':['input_tokens','output_tokens']})
    return {'schema_version':1,'task':task,'inference_method':'infer.submit','input_modalities':modalities,'file_types':{m:FORMATS[m] for m in modalities},
            'input_schema':input_schema,'options_schema':options,'output_schema':{'type':'object','properties':fields,'required':list(fields)},'constraints':notes,
            'preprocessing':'Send text or uploaded original media bytes; the daemon decodes, preprocesses and tokenizes for the registered model.',
            'format_evidence':'Decoder support; per-model and per-file certification is narrower.'}

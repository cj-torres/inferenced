"""Public, model-specific call contracts. No model loading or runtime imports."""
import copy,json
from pathlib import Path
from . import whisper_models
from . import florence, clap, ctc_asr, visual_models
from .recipes import SIGLIP_RECIPES
from . import text_rerankers
from .causal_lm import IDS as CAUSAL_LMS, T5_ID
from .masked_lm import IDS as MASKED_LMS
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
    modalities=['text'] if recipe in (*CAUSAL_LMS, *MASKED_LMS) or 'legacy_profile_id' in model or recipe in (*TEXT_ENCODERS, *text_rerankers.IDS) else {**{key:['audio'] for key in ctc_asr.IDS}, florence.ID: ['image'], clap.ID: ['audio','text'], **{key: ['text', 'image'] for key in (*SIGLIP_RECIPES,*visual_models.IDS)},'vit-imagenet.v1':['image','text'],'dinov2-base.v1':['image'],**{key:['audio','video'] for key in whisper_models.IDS},'qwen3vl.v1':['text','image','video']}.get(recipe,[])
    choices=[p for p in input_schema['$defs']['part']['oneOf'] if p['properties']['type']['const'] in modalities]
    for p in choices:
        if p['properties']['type']['const']=='video':p['properties']['use']={'const':'audio' if recipe in whisper_models.IDS else 'visual'}
    input_schema['$defs']['part']['oneOf']=choices
    options=copy.deepcopy(branch.get('options',obj({})))
    if recipe in (*CAUSAL_LMS, *MASKED_LMS) or 'legacy_profile_id' in model or recipe in (*SIGLIP_RECIPES,*visual_models.IDS,*visual_models.IMAGE_IDS) or recipe in (*TEXT_ENCODERS, *text_rerankers.IDS):
        # The task schemas keep item definitions inline; constrain all items.
        def constrain(value):
            if isinstance(value,dict):
                if value.get('type')=='object' and 'parts' in value.get('properties',{}):value['properties']['parts']['maxItems']=1
                for child in value.values():constrain(child)
            elif isinstance(value,list):
                for child in value:constrain(child)
        constrain(input_schema)
        notes.append('Exactly one part per item.')
    if recipe == florence.ID:
        messages = input_schema['properties']['messages']
        messages['maxItems'] = 1
        messages['items']['properties']['role'] = {'const':'user'}
        messages['items']['properties']['parts']['maxItems'] = 1
        options = obj({'temperature':{'const':0}, 'max_new_tokens':{'type':'integer','minimum':1,
                       'maximum':48,'default':48}},required=[])
        notes.append('One user image generates a greedy Florence <CAPTION> response with up to 48 output tokens.')
    if recipe == clap.ID:
        variants = {part['properties']['type']['const']: part for part in choices}
        def single(modality):
            return obj({'parts': {'type':'array', 'minItems':1, 'maxItems':1, 'items':variants[modality]}})
        input_schema['properties']['query'] = single('audio')
        input_schema['properties']['candidates']['items'] = single('text')
        notes.append('Supply one audio clip or range up to ten seconds and text labels of up to 77 tokens. Scores are audio-to-text similarity logits in candidate order.')
    if recipe in CAUSAL_LMS:
        settings = contract['settings']
        messages = input_schema['properties']['messages']
        messages['maxItems'] = 1
        messages['items']['properties']['role'] = {'const':'user'}
        options = obj({'temperature':{'const':0}, 'max_new_tokens':options['properties']['max_new_tokens']}, required=[])
        options['properties']['max_new_tokens']['maximum'] = settings['max_output_tokens']
        if recipe == T5_ID:
            notes.append('Supply one source text, including its task prefix. The encoder accepts up to 512 tokens with EOS. Greedy decoding emits up to 128 new tokens.')
        else:
            notes.append(f"One user message with one text part, greedy decoding. The combined prompt and output limit is {settings['context_tokens']} tokens. Prompt format: {settings['prompt_format']}.")
    if recipe in MASKED_LMS:
        settings=contract['settings']
        notes.append(f"The query must contain exactly one {settings['mask']} and fit {settings['max_input_tokens']} tokens including special tokens. Each candidate must replace the mask with one ordinary token in context. Scores are probabilities over the full vocabulary in caller order.")
    if recipe in (*SIGLIP_RECIPES,*visual_models.IDS) and task=='scoring':notes.append('Compare image queries with text candidates, or text queries with image candidates; same-modality scoring is rejected.')
    if recipe == 'dinov2-base.v1':
        notes.append('Each image yields the L2-normalized 768-dimensional DINOv2 CLS representation.')
    if recipe == 'vit-imagenet.v1':
        variants = {p['properties']['type']['const']:p for p in choices}
        item = lambda kind: obj({'parts':{'type':'array','minItems':1,'maxItems':1,'items':variants[kind]}})
        input_schema['properties']['query'] = item('image')
        input_schema['properties']['candidates']['items'] = item('text')
        input_schema['properties']['candidates']['description'] = 'Use a numeric class ID (0–999) or an exact unambiguous label from class_labels.'
        input_schema['class_labels'] = contract['settings']['class_labels']
        notes.append('Scores are raw ImageNet classification logits for the selected classes in the submitted order.')
    if recipe in visual_models.IDS:
        notes.append('Image and text vectors use the same L2-normalized space. Pair scores are scaled cosine similarities. Text accepts up to 77 tokens including special tokens.')
    if recipe in text_rerankers.IDS:
        notes.append('Each score is the raw relevance logit for the query and one candidate, in candidate order. Larger values indicate greater relevance. Pairs use longest-first truncation to 512 tokens.')
    if recipe in TEXT_ENCODERS:
        settings=contract['settings']
        options['properties']['purpose']['default']='query'
        notes.append(f"The tokenizer accepts empty strings and truncates on the right at {settings['max_input_tokens']} tokens including the query prefix and special tokens. The receipt reports truncation for each item.")
        if settings.get('document_prefix'):
            notes.append(f"Queries use the prefix {settings['query_prefix']!r} and documents use {settings['document_prefix']!r}.")
        elif settings['query_prefix']:
            notes.append('Query-purpose inputs use a retrieval instruction. Document inputs are encoded without it.')
        if settings['normalization'] == 'none':
            notes.append('The model returns unnormalized vectors for dot-product retrieval.')
        else:
            notes.append('The model returns unit-length vectors.')
        if settings.get('representation') == 'dense':
            notes.append('This profile serves BGE-M3 dense embeddings.')
    if recipe in ctc_asr.IDS:
        input_schema['properties']['items'].update(minItems=1, maxItems=1)
        options = obj({'language':{'const':contract['settings']['language']}, 'timestamps':{'const':False}}, required=[])
        notes.append('Supply one audio selection from 25 ms through ten seconds. Decoding uses greedy CTC in the checkpoint language.')
    if recipe in whisper_models.IDS:
        input_schema['properties']['items'].update(minItems=1,maxItems=1)
        notes.append('Exactly one audio item or one video item with use=audio.')
    if recipe=='qwen3vl.v1':
        notes.append('At most four image/video parts per request; video uses visual frames.')
        if task=='generation':
            options['properties']['temperature']={'const':0}
            options['properties']['max_new_tokens']['maximum']=contract['settings'].get('max_output_tokens',128)
    fields={'task':{'const':task},'receipt':{'type':'object'}}
    if task=='embedding':
        dim=contract['settings']['dimension'] if recipe in (*TEXT_ENCODERS,*visual_models.IDS,'dinov2-base.v1') else contract.get('dimension')
        row={'type':'array','items':{'type':'number'},'minItems':dim or 1,'maxItems':dim or 4096}
        fields.update(vectors={'type':'array','items':row,'minItems':1,'maxItems':32},dimension={'const':dim} if dim else {'type':'integer','minimum':1,'maximum':4096})
    elif task=='scoring':
        fields.update(scores={'type':'array','items':{'type':'number'},'minItems':1,'maxItems':128},higher_is_better={'type':'boolean'},meaning={'type':'string'})
        if recipe in text_rerankers.IDS:
            fields['scores']['maxItems']=32
            fields.update(higher_is_better={'const':True}, meaning={'const':'relevance_logit'})
    elif task=='transcription':fields.update(text={'type':'string'},languages={'type':'array','items':{'type':'string'}},truncated={'type':'boolean'})
    elif task=='generation':fields.update(text={'type':'string'},finish_reason={'enum':['stop','length']},usage={'type':'object','properties':{'input_tokens':{'type':'integer'},'output_tokens':{'type':'integer'}},'required':['input_tokens','output_tokens']})
    return {'schema_version':1,'task':task,'inference_method':'infer.submit','input_modalities':modalities,'file_types':{m:FORMATS[m] for m in modalities},
            'input_schema':input_schema,'options_schema':options,'output_schema':{'type':'object','properties':fields,'required':list(fields)},'constraints':notes,
            'preprocessing':'Send text or uploaded original media bytes; the daemon decodes, preprocesses and tokenizes for the registered model.',
            'format_evidence':'Decoder support; per-model and per-file certification is narrower.'}

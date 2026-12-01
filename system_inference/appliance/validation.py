"""Strict syntax plus task-independent semantic checks for natural inputs."""
import functools
import json
from pathlib import Path
from jsonschema import Draft202012Validator
from . import whisper_models
from . import florence, clap, ctc_asr, visual_models
from ..protocol import Fault
from .recipes import SIGLIP_RECIPES
from . import text_rerankers
from .causal_lm import IDS as CAUSAL_LMS
from .masked_lm import IDS as MASKED_LMS
from .text_encoders import IDS as TEXT_ENCODERS


@functools.lru_cache(maxsize=4)
def validator(name):
    return Draft202012Validator(json.loads((Path(__file__).parent/'data'/name).read_text()))


def validate(value, schema):
    errors = sorted(validator(schema).iter_errors(value), key=lambda e: str(list(e.path)))
    if errors:
        error = errors[0]
        location = '.'.join(map(str, error.path)) or 'request'
        raise Fault('PROTOCOL_ERROR', 'Invalid '+location+' for '+schema)


def tensor_input(request, *, local=False):
    """Explicit task wins, otherwise recognize a map of typed tensor envelopes."""
    if 'task' in request:
        return request['task'] == 'tensor'
    payload = request.get('input')
    if 'network' in request:
        return True
    sources = {'values', 'blob_id', 'path'} if local else {'values', 'blob_id'}
    return isinstance(payload, dict) and bool(payload) and all(
        isinstance(item, dict) and {'dtype', 'shape'} <= item.keys() and sources.intersection(item)
        for item in payload.values()
    )


def parts(request):
    value = request['input']
    if request['task'] == 'generation':
        return [part for message in value['messages'] for part in message['parts']]
    if request['task'] == 'scoring':
        return [part for item in [value['query'], *value['candidates']] for part in item['parts']]
    return [part for item in value['items'] for part in item['parts']]


def request(value, *, local=False):
    validate(value, 'local-request.schema.json' if local else 'natural-request.schema.json')
    text_bytes = 0
    for part in parts(value):
        if part['type'] == 'text':
            encoded = part['text'].encode('utf-8', 'strict')
            if len(encoded) > 65536:
                raise Fault('INPUT_LIMIT', 'Text item exceeds its UTF-8 byte budget')
            text_bytes += len(encoded)
        if 'range' in part and part['range']['end_seconds'] <= part['range']['start_seconds']:
            raise Fault('PROTOCOL_ERROR', 'Media time range must have increasing endpoints')
        if part['type'] == 'video' and part['use'] == 'visual' and 'audio_track' in part:
            raise Fault('PROTOCOL_ERROR', 'Visual-only input cannot select an audio track')
    if text_bytes > 262144:
        raise Fault('INPUT_LIMIT', 'Text exceeds aggregate UTF-8 byte budget')
    if value['task'] == 'transcription':
        xs = parts(value)
        if len(xs) != 1 or not (xs[0]['type'] == 'audio' or xs[0]['type'] == 'video' and xs[0]['use'] == 'audio'):
            raise Fault('UNSUPPORTED_MODALITY', 'Transcription requires one audio input or selected video audio')
    return value


def model_request(value,model):
    """Reject unsupported task semantics before model loading or media decoding."""
    if value['task']!=model['task']:
        raise Fault('UNSUPPORTED_TASK','Request task differs from registered model')
    xs=parts(value);recipe=model.get('recipe')
    if 'legacy_profile_id' in model:
        if any(p['type']!='text' for p in xs):raise Fault('UNSUPPORTED_MODALITY','Legacy text profile requires text')
    elif recipe in text_rerankers.IDS:
        value_input = value['input']
        for item in (value_input['query'], *value_input['candidates']):
            if len(item['parts']) != 1 or item['parts'][0]['type'] != 'text':
                raise Fault('UNSUPPORTED_MODALITY', 'Each reranker query and candidate requires one text part')
    elif recipe in TEXT_ENCODERS:
        if any(len(item['parts']) != 1 or item['parts'][0]['type'] != 'text' for item in value['input']['items']):
            raise Fault('UNSUPPORTED_MODALITY','The text encoder accepts one text part per item')
    elif recipe == florence.ID:
        messages = value['input']['messages']
        if len(messages) != 1 or messages[0]['role'] != 'user' or len(xs) != 1 or xs[0]['type'] != 'image':
            raise Fault('UNSUPPORTED_MODALITY','Florence captioning requires a single user image')
        options = value.get('options',{})
        if set(options) - {'max_new_tokens','temperature'} or options.get('temperature',0) != 0:
            raise Fault('UNSUPPORTED_OPTION','Florence image captions use greedy decoding')
        if options.get('max_new_tokens',48) > 48:
            raise Fault('TOKEN_LIMIT','Florence image captions accept up to 48 generated tokens')
    elif recipe == clap.ID:
        payload = value['input']
        if len(payload['query']['parts']) != 1 or payload['query']['parts'][0]['type'] != 'audio':
            raise Fault('UNSUPPORTED_MODALITY','CLAP scoring requires one audio query')
        if any(len(item['parts']) != 1 or item['parts'][0]['type'] != 'text' for item in payload['candidates']):
            raise Fault('UNSUPPORTED_MODALITY','Each CLAP candidate must be one text label')
    elif recipe in CAUSAL_LMS:
        messages=value['input']['messages']
        if (len(messages)!=1 or messages[0]['role']!='user' or len(xs)!=1 or xs[0]['type']!='text'):
            raise Fault('UNSUPPORTED_MODALITY','This decoder accepts one user message with one text part')
        options=value.get('options',{})
        if set(options) - {'max_new_tokens','temperature'} or options.get('temperature',0)!=0:
            raise Fault('UNSUPPORTED_OPTION','This text generation recipe accepts only greedy temperature zero and max_new_tokens')
        if options.get('max_new_tokens',128)>model['contract']['settings']['max_output_tokens']:
            raise Fault('TOKEN_LIMIT','Requested generation exceeds the certified output token limit')
    elif recipe in MASKED_LMS:
        items=[value['input']['query'], *value['input']['candidates']]
        if any(len(item['parts']) != 1 or item['parts'][0]['type'] != 'text' for item in items):
            raise Fault('UNSUPPORTED_MODALITY','Masked language scoring requires one text part for the query and each candidate')
        mask=model['contract']['settings']['mask']
        if items[0]['parts'][0]['text'].count(mask) != 1:
            raise Fault('UNSUPPORTED_OPTION',f'The query requires exactly one {mask}')
    elif recipe in visual_models.IMAGE_IDS:
        payload = value['input']
        def only(item, kind):
            if len(item['parts']) != 1 or item['parts'][0]['type'] != kind:
                raise Fault('UNSUPPORTED_MODALITY', 'This vision recipe expects one ' + kind + ' part per item')
            return item['parts'][0]
        if recipe == 'vit-imagenet.v1':
            only(payload['query'], 'image')
            for candidate in payload['candidates']:
                visual_models.class_index(model['contract']['settings']['class_labels'], only(candidate, 'text')['text'])
        else:
            for item in payload['items']:
                only(item,'image')
    elif recipe in (*SIGLIP_RECIPES, *visual_models.IDS):
        items=value['input'].get('items') or [value['input']['query'],*value['input']['candidates']]
        if any(len(item['parts'])!=1 or item['parts'][0]['type'] not in ('text','image') for item in items):
            raise Fault('UNSUPPORTED_MODALITY','This image-text model requires individual text or image items')
        if value['task']=='scoring' and any(item['parts'][0]['type']==items[0]['parts'][0]['type'] for item in items[1:]):
            raise Fault('UNSUPPORTED_MODALITY','Image-text scoring compares images with text')
    elif recipe in ctc_asr.IDS:
        if len(xs) != 1 or xs[0]['type'] != 'audio':
            raise Fault('UNSUPPORTED_MODALITY', 'CTC transcription accepts one audio selection')
        options = value.get('options', {})
        language = model['contract']['settings']['language']
        if options.get('language', language) != language or options.get('timestamps', False):
            raise Fault('UNSUPPORTED_OPTION', 'CTC transcription uses the checkpoint language and returns plain text')
    elif recipe in whisper_models.IDS:
        pass  # Shared syntax validation already enforces one audio source.
    elif recipe=='qwen3vl.v1':
        if any(p['type'] not in ('text','image','video') or p['type']=='video' and p['use']!='visual' for p in xs):
            raise Fault('UNSUPPORTED_MODALITY','Qwen visual profile accepts text, images and visual video')
        if sum(p['type']!='text' for p in xs)>4:raise Fault('INPUT_LIMIT','Qwen visual profile accepts at most four media parts')
        options=value.get('options',{})
        if options.get('temperature',0)!=0:raise Fault('UNSUPPORTED_OPTION','Certified Qwen generation requires zero temperature')
        if options.get('max_new_tokens',128)>model['contract']['settings'].get('max_output_tokens',128):raise Fault('TOKEN_LIMIT','Output exceeds certified token limit')
    else:raise Fault('NEEDS_ADAPTER','Model has no installed natural-input validator')
    return value

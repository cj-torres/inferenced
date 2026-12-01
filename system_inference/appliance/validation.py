"""Strict syntax plus task-independent semantic checks for natural inputs."""
import functools
import json
from pathlib import Path
from jsonschema import Draft202012Validator
from ..protocol import Fault
from .recipes import SIGLIP_RECIPES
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
    elif recipe in TEXT_ENCODERS:
        if any(len(item['parts']) != 1 or item['parts'][0]['type'] != 'text' for item in value['input']['items']):
            raise Fault('UNSUPPORTED_MODALITY','The text encoder accepts one text part per item')
    elif recipe in SIGLIP_RECIPES:
        items=value['input'].get('items') or [value['input']['query'],*value['input']['candidates']]
        if any(len(item['parts'])!=1 or item['parts'][0]['type'] not in ('text','image') for item in items):
            raise Fault('UNSUPPORTED_MODALITY','SigLIP requires individual text or image items')
        if value['task']=='scoring' and any(item['parts'][0]['type']==items[0]['parts'][0]['type'] for item in items[1:]):
            raise Fault('UNSUPPORTED_MODALITY','SigLIP scoring compares images with text')
    elif recipe=='whisper.v1':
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

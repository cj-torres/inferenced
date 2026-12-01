import copy,json
from pathlib import Path
import pytest
from jsonschema import Draft202012Validator
from system_inference.appliance.io_contracts import describe_io
from system_inference.appliance.v4.packages import CompactCatalogue

ROOT=Path(__file__).resolve().parents[1]

def model(task='scoring',recipe='siglip2.v1'):
    return {'task':task,'recipe':recipe,'contract':{'settings':{'max_output_tokens':128}}}

@pytest.mark.parametrize('task,recipe',[('embedding','siglip2.v1'),('scoring','siglip2.v1'),('embedding','siglip2-pillow.v1'),('scoring','siglip2-pillow.v1'),('transcription','whisper.v1'),('embedding','qwen3vl.v1'),('generation','qwen3vl.v1')])
def test_io_schemas_self_contained(task,recipe):
    io=describe_io(model(task,recipe))
    for key in ('input_schema','options_schema','output_schema'):Draft202012Validator.check_schema(io[key])
    assert io['inference_method']=='infer.submit'


def test_siglip_and_whisper_inputs():
    io=describe_io(model());validator=Draft202012Validator(io['input_schema'])
    assert validator.is_valid({'query':{'parts':[{'type':'image','blob_id':'b_'+'a'*32}]},'candidates':[{'parts':[{'type':'text','text':'a cat'}]}]})
    assert not validator.is_valid({'query':{'parts':[{'type':'audio','blob_id':'b_'+'a'*32}]},'candidates':[{'parts':[{'type':'text','text':'a cat'}]}]})
    io=describe_io(model('transcription','whisper.v1'));validator=Draft202012Validator(io['input_schema'])
    assert validator.is_valid({'items':[{'parts':[{'type':'audio','blob_id':'b_'+'a'*32}]}]})
    assert not validator.is_valid({'items':[{'parts':[{'type':'text','text':'a cat'}]}]})


def test_tensor_shapes_and_legacy_embedding_dimension():
    tensor=model('tensor','legacy.tensor');tensor['contract']={'inputs':{'x':{'dtype':'float32','shape':[[1,8],4]}},'outputs':{'y':{'dtype':'float32','shape':[[1,8],3]}}}
    io=describe_io(tensor);v=Draft202012Validator(io['input_schema'])
    assert v.is_valid({'x':{'dtype':'float32','shape':[1,4],'values':[1,2,3,4]}})
    assert not v.is_valid({'x':{'dtype':'float32','shape':[9,4],'values':[1,2,3,4]}})
    legacy=model('embedding','legacy.bert');legacy.update(legacy_profile_id='x');legacy['contract']['dimension']=384
    io=describe_io(legacy)
    assert io['input_modalities']==['text']
    assert io['output_schema']['properties']['vectors']['items']['maxItems']==384

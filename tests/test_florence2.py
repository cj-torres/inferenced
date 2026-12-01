import hashlib
import json

import pytest

from system_inference.appliance import florence
from system_inference.appliance.io_contracts import describe_io
from system_inference.appliance.recipe_modules import pack_name
from system_inference.appliance.recipe_runtime import PACK_FOR_RECIPE
from system_inference.appliance.v4.planning import plan
from system_inference.appliance.validation import model_request
from system_inference.protocol import Fault


def test_caption_contract_is_one_image_with_greedy_decoding():
    model = {'task':'generation','recipe':florence.ID,'contract':{'settings':florence.SPEC['settings']}}
    part = {'type':'image','blob_id':'b_fixture'}
    req = {'task':'generation','input':{'messages':[{'role':'user','parts':[part]}]}}
    assert pack_name(florence.ID) == PACK_FOR_RECIPE[florence.ID] == 'florence2'
    assert model_request(req,model) == req
    io = describe_io(model)
    assert io['input_modalities'] == ['image']
    assert io['options_schema']['properties']['max_new_tokens']['maximum'] == 48
    req['options'] = {'max_new_tokens':49}
    with pytest.raises(Fault,match='48 generated tokens'):
        model_request(req,model)
    req['options'] = {'temperature':1}
    with pytest.raises(Fault,match='greedy'):
        model_request(req,model)
    req['input']['messages'][0]['parts'].append({'type':'text','text':'Describe this'})
    with pytest.raises(Fault,match='single user image'):
        model_request(req,model)


def test_florence_source_includes_only_bound_checkpoint_data(tmp_path,monkeypatch):
    content = {name:name.encode() for name in florence.ASSETS}
    content['config.json'] = json.dumps({'model_type':'florence2','architectures':['Florence2ForConditionalGeneration']}).encode()
    monkeypatch.setattr(florence,'ASSETS',{name:hashlib.sha256(data).hexdigest() for name,data in content.items()})
    content['modeling_florence2.py'] = b'this repository source is not part of the worker'
    files,available = [],{}
    for name, data in content.items():
        path = tmp_path/name
        path.write_bytes(data)
        available[name] = str(path)
        files.append({'source_key':'main','file_id':name,'path':name,'encoded_bytes':len(data)})
    doc = {'sources':[{'source_key':'main'}],'files':files}
    request = {'targets':['cpu'],'require_all_targets':True,'task':'generation'}
    result = plan(doc,available,request)
    assert result['kind'] == florence.KIND and {f['path'] for f in result['files']} == set(florence.ASSETS)
    (tmp_path/'model.safetensors').write_bytes(b'changed')
    with pytest.raises(Fault,match='differ'):
        plan(doc,available,request)


def test_decoder_forces_bos_and_blocks_previously_generated_trigram():
    np = pytest.importorskip('numpy')
    pipeline = pytest.importorskip('inferenced_recipe_florence2.pipeline')
    values = np.array([0.,1.,4.,2.,3.])
    assert pipeline.select(values,[2]) == 0
    assert pipeline.select(values,[2,0,1,2,0,1]) == 4
    assert pipeline.select(values,[2,0,1,3,4]) == 2


def test_inference_generate_uses_each_models_output_limit_by_default():
    from system_inference.appliance.cli import natural, parser
    command = ['generate','florence2-base-caption','--image','picture.png']
    request,_ = natural(parser().parse_args(command))
    assert request['input']['messages'][0]['parts'] == [{'type':'image','path':'picture.png'}]
    assert 'max_new_tokens' not in request['options']
    explicit,_ = natural(parser().parse_args([*command,'--max-new-tokens','12']))
    assert explicit['options']['max_new_tokens'] == 12

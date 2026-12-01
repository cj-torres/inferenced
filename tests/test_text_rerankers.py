import hashlib
import json

import pytest
from jsonschema import Draft202012Validator

from system_inference.appliance import text_rerankers as rr
from system_inference.appliance.io_contracts import describe_io
from system_inference.appliance.recipe_modules import pack_name
from system_inference.appliance.recipes import RECIPES
from system_inference.appliance.results import validate_worker_result
from system_inference.appliance.v4.planning import plan
from system_inference.appliance.validation import model_request
from system_inference.protocol import Fault


@pytest.mark.parametrize('kind', rr.KINDS)
def test_reviewed_pairwise_classifier_plan(tmp_path, monkeypatch, kind):
    cfg = {**dict(zip(rr._FIELDS, rr.LAYOUTS[kind], strict=True)), 'id2label':{'0':'LABEL_0'},
           'hidden_act':'gelu', 'position_embedding_type':'absolute'}
    contents = {name:b'{}' for name in rr.PROCESSOR_FILES[kind]}
    contents['config.json'] = json.dumps(cfg).encode()
    contents['model.safetensors'] = b'fixture classifier'
    files, available, hashes = [], {}, {}
    for name, data in contents.items():
        path = tmp_path / name
        path.write_bytes(data)
        files.append({'path':name, 'source_key':'main', 'file_id':name, 'encoded_bytes':len(data)})
        available[name] = str(path)
        hashes[name] = hashlib.sha256(data).hexdigest()
    doc = {'files':files, 'sources':[{'source_key':'main'}]}
    request = {'targets':['cpu'], 'require_all_targets':True, 'task':'scoring'}
    with pytest.raises(Fault, match='configuration or tokenizer'):
        plan(doc, available, request)
    monkeypatch.setitem(rr.PROCESSOR_HASHES, kind, {k:v for k,v in hashes.items() if k != 'model.safetensors'})
    with pytest.raises(Fault, match='weights differ'):
        plan(doc, available, request)
    monkeypatch.setitem(rr.WEIGHTS, kind, hashes['model.safetensors'])
    valid = plan(doc, available, request)
    assert valid['kind'] == kind and valid['task'] == 'scoring'
    assert {f['path'] for f in valid['files']} == set(contents)
    assert pack_name(valid['recipe']) == 'text_embedding'
    for overrides in [{'task':'embedding'}, {'targets':['gpu']}]:
        with pytest.raises(Fault):
            plan(doc, available, {**request, **overrides})
    (tmp_path/'config.json').write_text(json.dumps({**cfg, 'id2label':{'0':'negative','1':'positive'}}))
    with pytest.raises(Fault, match='classifier matches'):
        plan(doc, available, request)


def test_text_pair_schema_modalities_order_count_and_logit_semantics():
    model={'recipe':rr.IDS[0], 'task':'scoring', 'contract':{'settings':RECIPES[rr.MINILM]['settings']}}
    io=describe_io(model)
    assert io['input_modalities']==['text']
    text={'type':'text','text':'example'}
    item={'parts':[text]}
    request={'task':'scoring','input':{'query':item,'candidates':[item, item]}}
    assert Draft202012Validator(io['input_schema']).is_valid(request['input'])
    model_request(request, model)
    for parts in [[text,text], [{'type':'image','blob_id':'b_'+'a'*32}]]:
        bad={'task':'scoring','input':{'query':{'parts':parts},'candidates':[item]}}
        assert not Draft202012Validator(io['input_schema']).is_valid(bad['input'])
        with pytest.raises(Fault,match='requires one text'):
            model_request(bad,model)
    fields=io['output_schema']['properties']
    assert fields['meaning']=={'const':'relevance_logit'} and fields['higher_is_better']=={'const':True}
    mid='sha256:'+'a'*64
    result={'task':'scoring', 'scores':[3.0], 'higher_is_better':True, 'meaning':'relevance_logit',
            'receipt':{'model_id':mid,'execution_id':mid,'placement':'cpu'}}
    with pytest.raises(Fault, match='number of requested candidates'):
        validate_worker_result(result,{**model,'model_id':mid},mid,request)

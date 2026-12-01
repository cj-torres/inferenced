import json
import pytest
from system_inference.appliance.v4.planning import plan
from system_inference.protocol import Fault


def test_unknown_provider_uses_content_then_exact_assets(tmp_path):
    source={'sources':[{'source_key':'main','origin':{'provider':'unseen-store','reference':'thing','revision':'opaque'}}],'files':[
        {'file_id':'config','source_key':'main','path':'config.json','encoded_bytes':50},
        {'file_id':'weights','source_key':'main','path':'model.safetensors','encoded_bytes':100},
        {'file_id':'unrelated','source_key':'main','path':'other.safetensors','encoded_bytes':999},
    ]}
    req={'targets':['cpu'],'require_all_targets':True,'task':'scoring'}
    result=plan(source,{},req);assert [x['file_id'] for x in result['required_assets']]==['config']
    config=tmp_path/'config.json';config.write_text(json.dumps({'model_type':'siglip2'}))
    available={'config':str(config)};result=plan(source,available,req)
    assert [x['file_id'] for x in result['required_assets']]==['weights']
    available['weights']='not opened by metadata planner'
    result=plan(source,available,req);assert result['status']=='READY'
    assert {x['file_id'] for x in result['files']}=={'config','weights'}
    assert result['recipe'] == 'siglip2-pillow.v1'
    assert plan(source, available, {**req, 'recipe_id': 'siglip2.v1'})['recipe'] == 'siglip2.v1'


def test_ambiguous_task_and_no_code_loading(tmp_path):
    p=tmp_path/'config.json';p.write_text(json.dumps({'model_type':'siglip2','auto_map':{'AutoModel':'evil.py'}}))
    src={'sources':[{'source_key':'main'}],'files':[{'file_id':'config','source_key':'main','path':'config.json','encoded_bytes':p.stat().st_size}]}
    result=plan(src,{'config':str(p)},{'targets':['cpu'],'require_all_targets':False})
    assert result['required_fields']['task']['enum']==['embedding','scoring']
    p.write_text(json.dumps({'model_type':'unknown','auto_map':{'AutoModel':'evil.py'}}))
    with pytest.raises(Fault,match='No installed recipe'):plan(src,{'config':str(p)},{'targets':['cpu']})

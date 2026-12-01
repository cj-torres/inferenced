import hashlib
import json

import pytest
from jsonschema import Draft202012Validator

from system_inference.appliance import visual_models
from system_inference.appliance.io_contracts import describe_io
from system_inference.appliance.recipe_modules import pack_name
from system_inference.appliance.recipes import RECIPES
from system_inference.appliance.v4.planning import plan
from system_inference.appliance.validation import model_request
from system_inference.protocol import Fault


@pytest.mark.parametrize('kind', visual_models.CLIP_KINDS)
def test_pinned_clip_planner_selects_only_the_transformers_weights(tmp_path, monkeypatch, kind):
    spec=visual_models.PROFILES[kind]
    config={'architectures':['CLIPModel'],'model_type':'clip'}
    contents={p:b'{}' for p in visual_models.FILES}
    contents.update({'model.safetensors':b'unreviewed', 'pytorch_model.bin':b'other', 'open_clip_model.safetensors':b'openclip',
                     'config.json':json.dumps(config).encode(),spec['weight']:b'weights'})
    available={}; entries=[]; sha={}
    for name,content in contents.items():
        path=tmp_path/name;path.write_bytes(content)
        available[name]=str(path);sha[name]=hashlib.sha256(content).hexdigest()
        entries.append({'path':name,'file_id':name,'encoded_bytes':len(content),'source_key':'main'})
    monkeypatch.setitem(spec,'config',visual_models.digest(config))
    d={'files':entries,'sources':[{'source_key':'main'}]}
    request={'targets':['cpu'],'require_all_targets':True,'task':'scoring'}
    with pytest.raises(Fault,match='reviewed checkpoint'):
        plan(d,available,request)
    monkeypatch.setitem(spec,'sha256',sha[spec['weight']])
    monkeypatch.setitem(spec,'processor',visual_models.digest({p:sha[p] for p in visual_models.FILES}))
    result=plan(d,available,request)
    assert {f['path'] for f in result['files']}==set((*visual_models.FILES,spec['weight']))
    assert result['kind']==kind and pack_name(result['recipe'])=='siglip2'
    assert plan(d,available,{**request,'task':'embedding'})['status']=='READY'
    (tmp_path/'tokenizer.json').write_text('{"changed":true}')
    with pytest.raises(Fault,match='reviewed checkpoint'):
        plan(d,available,request)


def test_clip_schema_requires_cross_modal_pairs_and_gives_embedding_dimension():
    kind='clip-large-p14';spec=RECIPES[kind]
    m={'task':'scoring','recipe':spec['recipe'],'contract':{'settings':spec['settings']}}
    text={'parts':[{'type':'text','text':'red'}]}
    image={'parts':[{'type':'image','blob_id':'b_'+'a'*32}]}
    io=describe_io(m)
    assert set(io['input_modalities'])=={'image','text'}
    for query,candidate in [(image,text),(text,image)]:
        inputs={'query':query,'candidates':[candidate]}
        assert Draft202012Validator(io['input_schema']).is_valid(inputs)
        model_request({'task':'scoring','input':inputs},m)
    with pytest.raises(Fault,match='images with text'):
        model_request({'task':'scoring','input':{'query':text,'candidates':[text]}},m)
    assert describe_io({**m,'task':'embedding'})['output_schema']['properties']['dimension']=={'const':768}


def test_image_only_recipes_expose_correct_query_and_candidate_types():
    text={'parts':[{'type':'text','text':'1'}]}
    image={'parts':[{'type':'image','blob_id':'b_'+'a'*32}]}
    labels=['bird','crane','crane','boar']
    model={'task':'scoring','recipe':'vit-imagenet.v1','contract':{'settings':{'class_labels':labels}}}
    schema=describe_io(model)['input_schema']
    assert schema['class_labels']==labels
    check=Draft202012Validator(schema)
    assert check.is_valid({'query':image,'candidates':[text]})
    assert not check.is_valid({'query':text,'candidates':[image]})
    assert visual_models.class_index(labels,'2')==2
    assert visual_models.class_index(labels,'boar')==3
    for wrong in ['crane','unknown','01','0.5','250']:
        with pytest.raises(Fault):
            visual_models.class_index(labels,wrong)
    dino={'task':'embedding','recipe':'dinov2-base.v1','contract':{'settings':{'dimension':768}}}
    io=describe_io(dino)
    assert io['input_modalities']==['image'] and io['output_schema']['properties']['dimension']=={'const':768}
    with pytest.raises(Fault,match='one image part'):
        model_request({'task':'embedding','input':{'items':[text]}},dino)


def test_portable_vit_binds_label_order_to_reviewed_processor(tmp_path, monkeypatch):
    from system_inference.appliance.v4.import_worker import check_recipe_settings
    labels = [f'label {i}' for i in range(1000)]
    config = {'id2label':{str(i):label for i,label in enumerate(labels)}}
    (tmp_path/'config.json').write_text(json.dumps(config))
    recipe = {'id':'vit-imagenet.v1', 'version':'1'}
    settings = {**RECIPES['vit-imagenet']['settings'], 'class_labels':labels}
    with pytest.raises(Fault, match='reviewed vision checkpoint'):
        check_recipe_settings(tmp_path, recipe, 'scoring', settings)
    monkeypatch.setitem(visual_models.PROFILES['vit-imagenet'], 'config', visual_models.digest(config))
    check_recipe_settings(tmp_path, recipe, 'scoring', settings)
    with pytest.raises(Fault, match='supported recipe variant'):
        check_recipe_settings(tmp_path, recipe, 'scoring', {**settings,'class_labels':list(reversed(labels))})

import hashlib
import json

import pytest

from system_inference.appliance import clap
from system_inference.appliance.io_contracts import describe_io
from system_inference.appliance.recipe_modules import pack_name
from system_inference.appliance.recipe_runtime import PACK_FOR_RECIPE
from system_inference.appliance.v4.planning import plan
from system_inference.appliance.validation import model_request
from system_inference.protocol import Fault


def test_audio_query_and_text_candidates():
    model = {'task':'scoring', 'recipe':clap.ID, 'contract':{'settings':clap.SPEC['settings']}}
    assert pack_name(clap.ID) == PACK_FOR_RECIPE[clap.ID] == 'clap'
    io = describe_io(model)
    assert io['input_modalities'] == ['audio','text']
    query = {'parts':[{'type':'audio','blob_id':'b_fixture'}]}
    label = {'parts':[{'type':'text','text':'human speech'}]}
    req = {'task':'scoring', 'input':{'query': query, 'candidates':[label]}}
    assert model_request(req,model) == req
    fields = io['input_schema']['properties']
    assert fields['query']['properties']['parts']['items']['properties']['type'] == {'const':'audio'}
    assert fields['candidates']['items']['properties']['parts']['items']['properties']['type'] == {'const':'text'}
    req['input'] = {'query':label, 'candidates':[query]}
    with pytest.raises(Fault, match='one audio query'):
        model_request(req, model)
    req['input'] = {'query':query, 'candidates':[query]}
    with pytest.raises(Fault, match='one text label'):
        model_request(req, model)


def test_planning_binds_the_processor_and_original_weights(tmp_path, monkeypatch):
    values = {name:name.encode() for name in clap.ASSETS}
    values['config.json'] = json.dumps({'model_type':'clap','architectures':['ClapModel']}).encode()
    files = []
    available = {}
    for name,data in values.items():
        path = tmp_path/name
        path.write_bytes(data)
        available[name] = str(path)
        files.append({'source_key':'main','file_id':name,'path':name,'encoded_bytes':len(data)})
    monkeypatch.setattr(clap, 'ASSETS', {name:hashlib.sha256(data).hexdigest() for name,data in values.items()})
    doc = {'sources':[{'source_key':'main'}], 'files':files}
    target = {'targets':['cpu'], 'require_all_targets':True, 'task':'scoring'}
    assert plan(doc,available,target)['kind'] == clap.KIND
    (tmp_path/'preprocessor_config.json').write_bytes(b'other')
    with pytest.raises(Fault, match='differ'):
        plan(doc,available,target)


def test_overlong_audio_is_rejected_before_decode(monkeypatch):
    pytest.importorskip('numpy')
    from system_inference.appliance import media
    monkeypatch.setattr(media, 'probe', lambda *args:{
        'duration':11, 'streams':[{'codec_type':'audio','codec_name':'pcm_s16le','channels':1, 'index':0}]})
    def unexpected(*args):
        pytest.fail('Overlong audio reached the external decoder')
    monkeypatch.setattr(media, 'run', unexpected)
    with pytest.raises(Fault, match='10 seconds'):
        media.audio('unused', None, sample_rate=48000, max_seconds=10)


def test_short_silent_fusion():
    np = pytest.importorskip('numpy')
    module = pytest.importorskip('inferenced_recipe_clap.pipeline')
    bank = np.ones((513,64))
    value = module.short_features(np.zeros(1200, dtype=np.float32), bank)
    assert value.shape == (1,4,1001,64) and np.all(value == -100)
    for n in (0,480001):
        with pytest.raises(Fault, match='ten seconds'):
            module.short_features(np.zeros(n),bank)


def test_audio_header_inspection_without_image_dependencies(monkeypatch):
    import builtins
    import importlib
    pytest.importorskip('numpy')
    original = builtins.__import__
    def no_pillow(name, *args, **kwargs):
        if name == 'PIL' or name.startswith('PIL.'):
            pytest.fail('Audio-only workers must be able to inspect clip headers without Pillow')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', no_pillow)
    importlib.reload(importlib.import_module('system_inference.appliance.probe_command'))

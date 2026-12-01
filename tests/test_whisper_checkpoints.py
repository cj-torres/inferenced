import hashlib
import json

import pytest

from system_inference.appliance import whisper_models
from system_inference.appliance.recipes import RECIPES
from system_inference.appliance.v4.planning import plan
from system_inference.protocol import Fault


def config(kind):
    return {**dict(zip(whisper_models.FIELDS, whisper_models.DIMENSIONS[kind], strict=True)),
            'architectures':['WhisperForConditionalGeneration'], 'model_type':'whisper',
            'max_source_positions':1500, 'max_target_positions':448}


def test_whisper_compatible_layouts_and_original_turbo_contract():
    for kind in ('whisper', 'whisper-base', 'whisper-small'):
        assert whisper_models.kind_for(config(kind)) == kind
        assert RECIPES[kind]['recipe'] == 'whisper.v1'
    assert RECIPES['whisper']['source'] == 'openai/whisper-large-v3-turbo'
    assert RECIPES['whisper']['networks']['decoder'] == 'onnx/decoder_model_merged.onnx'
    for drift in [{'d_model':513}, {'vocab_size':51864}, {'decoder_layers':8}, {'auto_map':{}}]:
        with pytest.raises(Fault, match='Whisper configuration'):
            whisper_models.kind_for({**config('whisper-base'), **drift})


@pytest.mark.parametrize('kind', ['whisper-base','whisper-small'])
def test_whisper_pins_and_portable_onnx_routes(tmp_path, monkeypatch, kind):
    contents = {k:b'{}' for k in whisper_models.FILES}
    contents.update({'config.json':json.dumps(config(kind)).encode(), 'model.safetensors':b'fixture'})
    assets = []
    paths = {}
    digests = {}
    for key, content in contents.items():
        f = tmp_path / key
        f.write_bytes(content)
        assets.append({'file_id':key,'path':key,'source_key':'main','encoded_bytes':len(content)})
        paths[key] = str(f)
        digests[key] = hashlib.sha256(content).hexdigest()
    doc = {'sources':[{'source_key':'main'}],'files':assets}
    request = {'task':'transcription','targets':['cpu'],'require_all_targets':True,'recipe_id':'whisper.v1'}
    with pytest.raises(Fault, match='reviewed weights'):
        plan(doc, paths, request)
    weight = digests.pop('model.safetensors')
    pinned_processors = hashlib.sha256(json.dumps(digests,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    monkeypatch.setitem(whisper_models.PINNED, kind, (weight,pinned_processors))
    result = plan(doc, paths, request)
    assert result['status']=='READY' and result['kind']==kind
    assert {f['path'] for f in result['files']}==set(contents)
    assert RECIPES[kind]['networks']['decoder_cached']=='onnx/decoder_cached.onnx'
    (tmp_path/'preprocessor_config.json').write_text('{"feature_size": 128}')
    with pytest.raises(Fault,match='Whisper processor'):
        plan(doc,paths,request)


def test_capped_transcripts_mark_the_result_and_receipt(monkeypatch):
    import types
    worker = pytest.importorskip('inferenced_recipe_whisper.pipeline')
    pipeline = object.__new__(worker.Whisper)
    pipeline.settings = {'max_output_tokens':3,'on_token_limit':'truncate'}
    pipeline.context = types.SimpleNamespace(transforms=[])
    pipeline.tokenizer = types.SimpleNamespace(decode=lambda ids, **kwargs: 'transcribed words')
    monkeypatch.setattr(worker.media, 'audio', lambda *args, **kwargs: [0.0] * 20)
    request = {'task':'transcription','input':{'items':[{'parts':[{'type':'audio','blob_id':'blob'}]}]}}
    for count in (2,3):
        pipeline.decode_window = lambda *args: ([42] * count, 'en')
        result = pipeline.process(request, {'blob':'fixture.wav'})
        assert result['truncated'] == pipeline.context.transforms[-1]['truncated'] == (count == 3)


def test_portable_whisper_accepts_each_supported_contract(tmp_path):
    from system_inference.appliance.v4.import_worker import check_recipe_settings
    recipe = {'id':'whisper.v1','version':'1'}
    for key in whisper_models.DIMENSIONS:
        check_recipe_settings(tmp_path, recipe, 'transcription', RECIPES[key]['settings'])
    with pytest.raises(Fault, match='supported recipe variant'):
        check_recipe_settings(tmp_path, recipe, 'transcription', {'max_output_tokens':2000})


def test_ctranslate2_checkpoint_and_full_processor_are_bound(tmp_path, monkeypatch):
    config = {'lang_ids':[50259], 'suppress_ids':[], 'suppress_ids_begin':[]}
    request = {'task':'transcription','targets':['cpu'],'require_all_targets':True,'recipe_id':whisper_models.CT2_ID}
    contents = {'config.json':json.dumps(config).encode(), 'vocabulary.txt':b'tokens',
                'tokenizer.json':b'{}','model.bin':b'ct2 binary', 'model.safetensors':b'unrelated HF model'}
    paths, entries, digests = {}, [], {}
    for name,data in contents.items():
        f = tmp_path/name
        f.write_bytes(data)
        paths[name] = str(f)
        digests[name] = hashlib.sha256(data).hexdigest()
        entries.append({'file_id':name,'path':name,'source_key':'main','encoded_bytes':len(data)})
    source = {'sources':[{'source_key':'main'}],'files':entries}
    with pytest.raises(Fault, match='Whisper configuration'):
        plan(source, paths, request)
    def fingerprint(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',',':')).encode()).hexdigest()
    monkeypatch.setattr(whisper_models, 'CT2_CONFIG', fingerprint(config))
    with pytest.raises(Fault, match='reviewed weights'):
        plan(source, paths, request)
    monkeypatch.setitem(whisper_models.PINNED, whisper_models.CT2, (digests['model.bin'], fingerprint({
        k:digests[k] for k in whisper_models.CT2_FILES})))
    result = plan(source, paths, request)
    assert result['kind'] == whisper_models.CT2
    assert {f['path'] for f in result['files']} == {*whisper_models.CT2_FILES, 'model.bin'}
    (tmp_path/'vocabulary.txt').write_text('different tokens')
    with pytest.raises(Fault, match='Whisper processor'):
        plan(source, paths, request)

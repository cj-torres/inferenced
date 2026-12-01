import hashlib
import json

import pytest
from jsonschema import Draft202012Validator

from system_inference.appliance import text_encoders
from system_inference.appliance.io_contracts import describe_io
from system_inference.appliance.recipe_modules import pack_name
from system_inference.appliance.recipe_runtime import PACK_FOR_RECIPE
from system_inference.appliance.recipes import RECIPES
from system_inference.appliance.v4 import planning
from system_inference.appliance.validation import model_request, request
from system_inference.protocol import Fault


def source(tmp_path, kind):
    cls = kind == 'bge-cls'
    metadata = {
        'config.json': {
            'model_type':'bert', 'architectures':['BertModel'], 'hidden_size':384,
            'num_attention_heads':12, 'intermediate_size':1536, 'vocab_size':30522,
            'max_position_embeddings':512, 'type_vocab_size':2, 'hidden_act':'gelu',
            'position_embedding_type':'absolute', 'pad_token_id':0, 'num_hidden_layers':12 if cls else 6,
        },
        'modules.json': [
            {'idx': i, 'name': str(i), 'type': 'sentence_transformers.models.' + name, 'path': path}
            for i, (name, path) in enumerate([('Transformer',''), ('Pooling','1_Pooling'), ('Normalize','2_Normalize')])
        ],
        '1_Pooling/config.json': {
            'word_embedding_dimension':384, 'pooling_mode_cls_token':cls, 'pooling_mode_mean_tokens':not cls,
            'pooling_mode_mean_sqrt_len_tokens':False, 'pooling_mode_max_tokens':False,
        },
        'sentence_bert_config.json': {'max_seq_length':512 if cls else 256, 'do_lower_case':cls},
    }
    entries, available = [], {}
    for name in (*text_encoders.PROCESSOR_FILES, 'model.safetensors', 'onnx/unrelated.onnx'):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        if name == 'model.safetensors':
            path.write_bytes(b'fixture-weights')
        else:
            path.write_text(json.dumps(metadata.get(name, {})))
        entries.append({'source_key':'main','path':name,'file_id':name,'encoded_bytes':path.stat().st_size})
        available[name] = str(path)
    return {'sources':[{'source_key':'main'}], 'files':entries}, available


REQUEST = {'targets':['cpu'], 'require_all_targets':True, 'task':'embedding'}


@pytest.mark.parametrize('kind', ['minilm-mean', 'bge-cls'])
def test_cpu_embedding_plan_requests_only_the_declared_source_layout(tmp_path, monkeypatch, kind):
    doc, available = source(tmp_path, kind)
    first = planning.plan(doc, {'config.json':available['config.json']}, REQUEST)
    assert {f['path'] for f in first['required_assets']} == set(text_encoders.LAYOUT_FILES)
    with pytest.raises(Fault, match='weights differ'):
        planning.plan(doc, available, REQUEST)
    monkeypatch.setitem(text_encoders.WEIGHTS, kind, hashlib.sha256(b'fixture-weights').hexdigest())
    result = planning.plan(doc, available, REQUEST)
    assert result['recipe'] == kind + '.v1'
    assert {f['path'] for f in result['files']} == set((*text_encoders.PROCESSOR_FILES, 'model.safetensors'))
    assert pack_name(result['recipe']) == PACK_FOR_RECIPE[result['recipe']] == 'text_embedding'
    with pytest.raises(Fault, match='CPU execution only'):
        planning.plan(doc, available, {**REQUEST, 'targets':['gpu']})


@pytest.mark.parametrize(('field','change'), [
    ('config.json', {'architectures':['BertForMaskedLM']}),
    ('config.json', {'architectures':['BertForSequenceClassification']}),
    ('config.json', {'hidden_size':768}),
    ('config.json', {'auto_map':{'AutoModel':'local.Encoder'}}),
    ('1_Pooling/config.json', {'pooling_mode_max_tokens':True}),
    ('sentence_bert_config.json', {'max_seq_length':512}),
])
def test_reject_other_bert_tasks_and_incompatible_pooling(tmp_path, field, change):
    doc, available = source(tmp_path, 'minilm-mean')
    path = tmp_path / field
    path.write_text(json.dumps({**json.loads(path.read_text()), **change}))
    with pytest.raises(Fault) as caught:
        planning.plan(doc, available, REQUEST)
    assert caught.value.code == 'NEEDS_ADAPTER'


def test_reject_missing_sentence_modules_and_unreviewed_module_stages(tmp_path):
    doc, available = source(tmp_path, 'bge-cls')
    missing = {**doc,'files':[f for f in doc['files'] if f['path'] != 'modules.json']}
    with pytest.raises(Fault, match='lacks the reviewed'):
        planning.plan(missing, available, REQUEST)
    path = tmp_path / 'modules.json'
    path.write_text(json.dumps(json.loads(path.read_text())[:-1]))
    with pytest.raises(Fault, match='modules, pooling'):
        planning.plan(doc, available, REQUEST)


def test_upstream_onnx_plan_verifies_every_external_graph_file(tmp_path, monkeypatch):
    from system_inference.registry import canonical, hash_file

    kind = 'multilingual-e5-large'
    doc, available = source(tmp_path, 'minilm-mean')
    config = json.loads((tmp_path / 'config.json').read_text())
    layout = [json.loads((tmp_path / name).read_text()) for name in text_encoders.LAYOUT_FILES]
    graphs = {}
    for name in ('onnx/model.onnx', 'onnx/model.onnx_data'):
        path = tmp_path / name
        path.write_bytes(name.encode())
        graphs[name] = hash_file(path)
        available[name] = str(path)
        doc['files'].append({'source_key': 'main', 'path': name, 'file_id': name, 'encoded_bytes': path.stat().st_size})
    profile = {
        'config_digest': hashlib.sha256(canonical(config)).hexdigest(),
        'layout_digest': hashlib.sha256(canonical(layout)).hexdigest(),
        'processor_sha256': {name: hash_file(tmp_path / name) for name in text_encoders.PROCESSOR_FILES},
        'graphs': graphs,
    }
    monkeypatch.setitem(text_encoders.PROFILES, kind, profile)
    monkeypatch.setitem(text_encoders.WEIGHTS, kind, hash_file(tmp_path / 'model.safetensors'))
    staged = dict(available)
    del staged['onnx/model.onnx_data']
    missing = planning.plan(doc, staged, REQUEST)
    assert [f['path'] for f in missing['required_assets']] == ['onnx/model.onnx_data']
    result = planning.plan(doc, available, REQUEST)
    assert result['kind'] == kind
    assert set(graphs) <= {file['path'] for file in result['files']}
    (tmp_path / 'onnx/model.onnx_data').write_bytes(b'changed')
    with pytest.raises(Fault, match='ONNX graph differs'):
        planning.plan(doc, available, REQUEST)


@pytest.mark.parametrize('kind', text_encoders.KINDS)
def test_embedding_call_contract_accepts_only_single_text_parts(kind):
    spec = RECIPES[kind]
    model = {'task':'embedding','recipe':spec['recipe'],'contract':{'settings':spec['settings']}}
    contract = describe_io(model)
    assert contract['input_modalities'] == ['text']
    assert contract['output_schema']['properties']['dimension'] == {'const':spec['settings']['dimension']}
    assert contract['options_schema']['properties']['purpose']['default'] == 'query'
    validator = Draft202012Validator(contract['input_schema'])
    text = {'type':'text','text':'water'}
    value = {'items':[{'parts':[text]}]}
    assert validator.is_valid(value)
    model_request({'task':'embedding','input':value}, model)
    for invalid in ([text, text], [{'type':'image','blob_id':'b_'+'a'*32}]):
        items = {'items':[{'parts':invalid}]}
        assert not validator.is_valid(items)
        with pytest.raises(Fault, match='one text part'):
            model_request({'task':'embedding','input':items}, model)


def test_text_batch_purpose_and_utf8_request_limits():
    def batch(strings, **options):
        items = [{'parts':[{'type':'text', 'text':s}]} for s in strings]
        return {'schema_version':1, 'task':'embedding', 'model':'mini', 'input':{'items':items}, 'options':options}

    for purpose in ('query', 'document'):
        request(batch(['', 'word ' * 1100] * 16, purpose=purpose))
    for invalid in [batch([]), batch(['word'] * 33), batch(['word'], purpose='classification')]:
        with pytest.raises(Fault) as error:
            request(invalid)
        assert error.value.code == 'PROTOCOL_ERROR'
    with pytest.raises(Fault, match='UTF-8 byte budget'):
        request(batch(['é' * 32769]))


def test_assembled_embedding_identity_and_export_provenance(tmp_path, monkeypatch):
    from system_inference.appliance.prepare import assemble

    kind = 'minilm-mean'
    source_root = tmp_path / RECIPES[kind]['source'].replace('/', '--')
    source_root.mkdir()
    _, available = source(source_root, kind)
    weights = hashlib.sha256(b'fixture-weights').hexdigest()
    monkeypatch.setitem(text_encoders.WEIGHTS, kind, weights)
    selected = set(text_encoders.PROCESSOR_FILES) | {'model.safetensors'}
    def record(path, name):
        return {'path':name, 'size':path.stat().st_size, 'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    records = [record(source_root / name, name) for name in available if name in selected]
    origin = {'repository':'local/source', 'revision':'test-revision'}
    def write_source(files):
        (source_root / 'acquisition.json').write_text(json.dumps({**origin, 'files':files}))
    write_source(records)
    exported = tmp_path / 'export'
    graph = exported / 'onnx/model.onnx'
    graph.parent.mkdir(parents=True)
    graph.write_bytes(b'graph fixture')
    export = {**origin, 'exporter':{'recipe':kind+'.fp32.v1'}, 'files':[record(graph, 'onnx/model.onnx')]}
    receipt = exported / 'acquisition.json'
    receipt.write_text(json.dumps(export))
    artifacts = tmp_path / 'artifacts'
    with pytest.raises(Fault, match='local ONNX export'):
        assemble(kind, 'embedding', tmp_path, artifacts)
    model = assemble(kind, 'embedding', tmp_path, artifacts, exported)
    assert {f['path'] for f in model['artifact_manifest']} == set(text_encoders.PROCESSOR_FILES) | {'onnx/model.onnx'}
    write_source(records[::-1])
    repeated = assemble(kind, 'embedding', tmp_path, artifacts, exported)
    assert repeated['model_id'] == model['model_id'] and repeated['vector_space_id'] == model['vector_space_id']
    for change in [{'revision':'another-pin'}, {'repository':'another/source'}, {'exporter':{'recipe':'bge-cls.fp32.v1'}}]:
        receipt.write_text(json.dumps({**export, **change}))
        with pytest.raises(Fault, match='export receipt'):
            assemble(kind, 'embedding', tmp_path, artifacts, exported)


def test_equal_configs_require_a_specific_checkpoint_and_its_own_weights(monkeypatch):
    from system_inference.registry import canonical

    config = {'model_type': 'bert', 'hidden_size': 42}
    digest = hashlib.sha256(canonical(config)).hexdigest()
    for kind, value in [('test-base', 'a' * 64), ('test-finetune', 'b' * 64)]:
        monkeypatch.setitem(text_encoders.PROFILES, kind, {'config_digest': digest})
        monkeypatch.setitem(text_encoders.WEIGHTS, kind, value)
    with pytest.raises(Fault, match='select a recipe_id'):
        text_encoders.encoder_kind(config)
    kind = text_encoders.encoder_kind(config, 'test-finetune.v1')
    assert kind == 'test-finetune'
    text_encoders.check_weights(kind, 'b' * 64)
    with pytest.raises(Fault, match='weights differ'):
        text_encoders.check_weights(kind, 'a' * 64)

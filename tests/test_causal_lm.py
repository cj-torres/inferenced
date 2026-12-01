import hashlib

import pytest

from system_inference.appliance import causal_lm
from system_inference.appliance.io_contracts import describe_io
from system_inference.appliance.recipe_modules import pack_name
from system_inference.appliance.recipe_runtime import PACK_FOR_RECIPE
from system_inference.appliance.recipes import RECIPES
from system_inference.appliance.v4.planning import plan
from system_inference.appliance.validation import model_request
from system_inference.protocol import Fault


def example(role='user', **options):
    return {'task':'generation','input':{'messages':[{'role':role,'parts':[{'type':'text','text':'A prompt'}]}]},
            'options':options}


def test_generation_contract_matches_greedy_text_only():
    spec = RECIPES['gpt2-greedy']
    model = {'task':'generation','recipe':spec['recipe'],'contract':{'settings':spec['settings']}}
    io = describe_io(model)
    assert io['input_modalities'] == ['text']
    assert set(io['options_schema']['properties']) == {'temperature','max_new_tokens'}
    assert io['input_schema']['properties']['messages']['maxItems'] == 1
    assert pack_name(model['recipe']) == PACK_FOR_RECIPE[model['recipe']] == 'causal_lm'
    assert model_request(example(), model)['task'] == 'generation'
    for unsupported in (example('system'), example(temperature=.5), example(stop=['.']), example(max_new_tokens=129)):
        with pytest.raises(Fault):
            model_request(unsupported, model)


def test_opt_pickle_only_admitted_for_precisely_bound_checkpoint(tmp_path, monkeypatch):
    kind='opt-125m-greedy'
    values={'config.json':b'{"architectures":["OPTForCausalLM"]}', 'pytorch_model.bin':b'fixture'}
    digests={name:hashlib.sha256(data).hexdigest() for name,data in values.items()}
    profile=causal_lm.PROFILES[kind]._replace(assets=digests)
    monkeypatch.setitem(causal_lm.PROFILES,kind,profile)
    available={}
    for name, value in values.items():
        (tmp_path/name).write_bytes(value)
        available[name]=str(tmp_path/name)
    doc={'sources':[{'source_key':'main'}], 'files':[{'path':name,'source_key':'main','file_id':name,'encoded_bytes':len(v)} for name,v in values.items()]}
    request={'targets':['cpu'],'require_all_targets':True,'task':'generation'}
    assert plan(doc,available,request)['kind']==kind
    (tmp_path/'pytorch_model.bin').write_bytes(b'unreviewed')
    with pytest.raises(Fault,match='differ'):
        plan(doc,available,request)


def test_greedy_stop_and_combined_context_limit():
    np=pytest.importorskip('numpy')
    module=pytest.importorskip('inferenced_recipe_causal_lm.pipeline')
    worker=module.CausalLM.__new__(module.CausalLM)
    worker.settings={'context_tokens':4,'eos_token_ids':[2]}
    worker.encode=lambda text:[4,3,1]
    worker.logits=lambda ids:np.array([1,2,0])
    _, tokens, _, finish=worker.decode('prompt',4)
    assert tokens==[1] and finish=='length'
    worker.logits=lambda ids:np.array([1,2,3])
    _, tokens, _, finish=worker.decode('prompt',4)
    assert tokens==[2] and finish=='stop'


def test_published_qwen_repetition_penalty_changes_next_token():
    np = pytest.importorskip('numpy')
    module = pytest.importorskip('inferenced_recipe_causal_lm.pipeline')
    worker = module.CausalLM.__new__(module.CausalLM)
    worker.settings = {'context_tokens':4,'eos_token_ids':[3],'repetition_penalty':1.1}
    worker.encode = lambda text: [0]
    worker.logits = lambda ids: np.array([10.0, 9.5, 5.0, 1.0])
    _, generated, values, _ = worker.decode('prompt', 1)
    assert generated == [1] and values == [9.5]


def test_t5_single_source_schema_keeps_separate_encoder_and_decoder_budgets():
    spec = RECIPES[causal_lm.T5]
    model = {'recipe':spec['recipe'], 'task':'generation', 'contract':{'settings':spec['settings']}}
    assert spec['networks'] == {'encoder':'onnx/encoder_model.onnx','decoder':'onnx/decoder_model.onnx'}
    assert pack_name(spec['recipe']) == PACK_FOR_RECIPE[spec['recipe']] == 'causal_lm'
    contract = describe_io(model)
    assert contract['options_schema']['properties']['max_new_tokens']['maximum'] == 128
    model_request(example('user', max_new_tokens=128), model)
    with pytest.raises(Fault, match='token limit'):
        model_request(example('user', max_new_tokens=129), model)


def test_t5_encodes_once_and_keeps_the_start_token_out_of_usage():
    from types import SimpleNamespace
    np = pytest.importorskip('numpy')
    module = pytest.importorskip('inferenced_recipe_causal_lm.t5_pipeline')
    worker = object.__new__(module.T5)
    worker.settings = {'max_input_tokens':2, 'max_output_tokens':2, 'decoder_start_token_id':0,'eos_token_ids':[1]}
    worker.tokenizer = SimpleNamespace(encode=lambda text, **kw:SimpleNamespace(ids=[2]*int(text)))
    calls = []
    def run(role, feed, outputs=None):
        calls.append((role, feed['input_ids'].tolist(), outputs))
        if role == 'encoder':
            return {'last_hidden_state':np.zeros((1,2,1))}
        values = [0,1,2] if len(calls)==2 else [0,2,1]
        return {'logits':np.array([[values]])}
    worker.run = run
    assert worker.decode('2', 2) == ([2,2], [2,1], [2.0,2.0], 'stop')
    assert calls == [('encoder',[[2,2]],None),('decoder',[[0]],['logits']),('decoder',[[0,2]],['logits'])]
    with pytest.raises(Fault, match='encoder limit'):
        worker.decode('3', 2)

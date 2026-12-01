import asyncio
from types import SimpleNamespace

import pytest

from system_inference.appliance import cli
from system_inference.appliance.description import input_overloads
from system_inference.appliance.results import validate_worker_result
from system_inference.appliance.service import PackageAPI
from system_inference.protocol import Fault


MODEL_ID = 'sha256:' + '1' * 64
EXECUTION_ID = 'sha256:' + '2' * 64
ARTIFACT_ID = 'sha256:' + '3' * 64
TENSORS = {'items': {'dtype': 'float32', 'shape': [1], 'values': [2.0]}}


def package(networks=('encoder',)):
    signature = {'items': {'dtype': 'float32', 'shape': [1]}}
    graphs = {role: {'path': f'onnx/{role}.onnx', 'sha256': '4' * 64,
                     'inputs': signature, 'outputs': signature,
                     'input_shape_limits': [{'items': [1]}]} for role in networks}
    return {'task': 'embedding', 'model_id': MODEL_ID, 'artifact_id': ARTIFACT_ID, 'package_id': 'package',
            'recipe': 'minilm-mean.v1', 'contract': {'settings': {'dimension': 384}},
            'networks': {role: graph['path'] for role, graph in graphs.items()},
            'artifact_manifest': [{'path': graph['path'], 'sha256': graph['sha256']} for graph in graphs.values()],
            'variants': [{'certified': True, 'execution': {'model_id': MODEL_ID, 'artifact_id': ARTIFACT_ID},
                          'evidence': {'tensor_graphs': graphs}}]}


def api_for(model, purposes=('query', 'run')):
    api = PackageAPI.__new__(PackageAPI)
    api.model = lambda uid, ref: model
    api.catalogue = SimpleNamespace(document={})
    api.broker = SimpleNamespace(config={'identities': {'42': {'classes': ['interactive'], 'purposes': purposes}}})
    api.inputs = SimpleNamespace(finish_job=lambda *args: None, retain=lambda *args: None)
    calls = []

    def create(uid, kind, timeout, run, **metadata):
        calls.append(run)
        return SimpleNamespace(id='job', public=lambda: {'job_id': 'job'})

    api.jobs = SimpleNamespace(create=create)
    return api, calls


def test_dispatch_by_input_preserves_one_model_and_graph_role():
    model = package()
    api, calls = api_for(model)
    async def infer(uid, bound, request, job):
        assert bound is model
        assert request['model'] == MODEL_ID
        return request

    api.native = SimpleNamespace(infer=infer)
    api.submit(42, {'model': 'same-name', 'input': TENSORS})
    api.submit(42, {'model': 'same-name', 'input': {'items': [{'parts': [{'type': 'text', 'text': 'hi'}]}]}})
    job = SimpleNamespace(phase=lambda stage: None)
    raw, text = [asyncio.run(call(job)) for call in calls]
    assert (raw['task'], raw['network'], raw['input']) == ('tensor', 'encoder', TENSORS)
    assert text['task'] == 'embedding' and 'network' not in text
    entries = input_overloads(model, {'input_modalities': ['text']})
    assert [row['input_type'] for row in entries] == ['natural', 'tensor']
    assert entries[1]['network'] == 'encoder' and entries[1]['requires_network'] is False


def test_tensor_role_authority_and_named_graph_on_multigraph_package():
    model = package(('encoder', 'decoder'))
    api, calls = api_for(model)
    request = {'model': 'same-name', 'input': TENSORS}
    for change, code in [({}, 'NEEDS_INPUT'), ({'network': '../encoder'}, 'PROFILE_MISMATCH'),
                         ({'network': None}, 'PROFILE_MISMATCH'), ({'task': 'embedding'}, 'PROTOCOL_ERROR')]:
        with pytest.raises(Fault) as failure:
            api.submit(42, {**request, **change})
        assert failure.value.code == code
    assert calls == []
    assert api.submit(42, {**request, 'network': 'decoder'}) == {'job_id': 'job'}
    unauthorised, calls = api_for(model, ('query',))
    with pytest.raises(Fault, match='not permitted'):
        unauthorised.submit(42, {**request, 'network': 'decoder'})
    assert calls == []


def test_missing_evidence_never_exposes_or_runs_raw_overload():
    model = package()
    model['variants'][0]['evidence'] = {}
    assert len(input_overloads(model, {'input_modalities': ['text']})) == 1
    api, jobs = api_for(model)
    with pytest.raises(Fault) as failure:
        api.submit(42, {'model': 'old-name', 'input': TENSORS})
    assert failure.value.code == 'NOT_CERTIFIED' and jobs == []


def test_supervisor_binds_raw_output_to_requested_graph_and_shape():
    model = package()
    request = {'model': 'same-name', 'task': 'tensor', 'network': 'encoder', 'input': TENSORS}
    result = {'task': 'tensor', 'network': 'encoder', 'outputs': TENSORS,
              'receipt': {'model_id': MODEL_ID, 'execution_id': EXECUTION_ID, 'placement': 'cpu'}}
    assert validate_worker_result(result, model, EXECUTION_ID, request) is result
    for change in [{'network': 'other'}, {'outputs': {'items': {'dtype': 'int64', 'shape': [1], 'values': [2]}}}]:
        with pytest.raises(Fault):
            validate_worker_result({**result, **change}, model, EXECUTION_ID, request)


def test_infer_cli_submits_named_tensors_without_tokenizing(tmp_path):
    seen = []
    def call(method, params):
        seen.append((method, params))
        return {'job_id': 'job'}
    options = SimpleNamespace(timeout=5, detach=True)
    assert cli.infer_value(SimpleNamespace(call=call), {'model': 'same-name', 'input': TENSORS},
                           tmp_path, options) == {'job_id': 'job'}
    assert [method for method, _ in seen] == ['infer.submit']
    assert seen[0][1]['request']['input'] == TENSORS


def test_tensor_blob_is_owned_size_checked_retained_and_cleaned(tmp_path):
    from system_inference.appliance.inputs import Inputs
    import base64

    api, calls = api_for(package())
    api.inputs = Inputs(tmp_path / 'inputs')
    token = api.inputs.begin(42, 4, 'application/octet-stream')['blob_id']
    send = {'model': 'same-name', 'input': {'items': {'dtype': 'float32', 'shape': [1], 'blob_id': token}}}
    with pytest.raises(Fault) as pending:
        api.submit(42, send)
    assert pending.value.code == 'INPUT_NOT_READY'
    api.inputs.chunk(42, token, 0, base64.b64encode(bytes(4)).decode())
    api.inputs.commit(42, token, 4)
    api.broker.config['identities']['43'] = api.broker.config['identities']['42']
    with pytest.raises(Fault) as wrong_uid:
        api.submit(43, send)
    assert wrong_uid.value.code == 'STALE_HANDLE' and not calls
    assert api.submit(42, send)['job_id'] == 'job'
    api.inputs.release(42, token)
    assert api.inputs.owned(42, token, committed=True, job_id='job').size == 4
    api.inputs.finish_job('job')
    assert token not in api.inputs.blobs


def test_cli_tensor_file_uses_opaque_upload_and_releases_reference(tmp_path):
    seen = []
    token = 'b_' + 'a' * 32
    def call(method, params):
        seen.append((method, params))
        return {'job_id': 'job'}
    def upload(path, timeout):
        assert path == str(tmp_path / 'tokens.i64') and timeout > 0
        return token
    value = {'model': 'm', 'input': {'ids': {'dtype': 'int64', 'shape': [1], 'path': 'tokens.i64'}}}
    args = SimpleNamespace(timeout=5, detach=True)
    cli.infer_value(SimpleNamespace(call=call, upload=upload), value, tmp_path, args)
    assert seen[0][1]['request']['input']['ids'] == {'dtype': 'int64', 'shape': [1], 'blob_id': token}
    assert seen[1] == ('input.release', {'blob_id': token})

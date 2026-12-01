import base64,copy,hashlib,json,os
from pathlib import Path
import pytest
from system_inference.appliance.v4.sources import Sources
from system_inference.appliance.v4.packages import Packages,CompactCatalogue
from system_inference.appliance.v4.common import Fault,identity,read
from system_inference.registry import digest


def source(store,uid=1000,data=b'abcdef',provider='custom-store'):
    s=[{'source_key':'main','origin':{'provider':provider,'reference':'weights/test','revision':'release-object-1'}}]
    token=store.create(uid,s,'test-create-00000001')['source_set_id']
    f={'file_id':'weights','source_key':'main','path':'weights.bin','encoded_bytes':len(data),'upstream_sha256':hashlib.sha256(data).hexdigest()}
    checksum=store.append(uid,token,0,[f],'test-inventory-0001')['inventory_digest']
    store.seal(uid,token,checksum,'test-seal-000000001');return token,f


def test_asset_resume_restart_identity_and_ownership(tmp_path):
    s=Sources(tmp_path);token,f=source(s);u=s.begin(1000,token,'weights','test-begin-00000001')['upload_id']
    chunk=base64.b64encode(b'abc').decode()
    assert s.chunk(1000,u,0,chunk)['offset']==3
    s=Sources(tmp_path)
    assert s.chunk(1000,u,0,chunk)['offset']==3
    with pytest.raises(Fault):s.chunk(1000,u,0,base64.b64encode(b'xyz').decode())
    with pytest.raises(Fault):s.describe(1001,token)
    assert s.describe(1000,token)['files'][0]['offset']==3
    s.chunk(1000,u,3,base64.b64encode(b'def').decode())
    result=s.commit(1000,u,6,f['upstream_sha256'],'test-commit-000001')
    assert result['state']=='VERIFIED'
    assert s.commit(1000,u,6,f['upstream_sha256'],'test-commit-000001')==result
    assert s.asset_path(s.get(1000,token),'weights').read_bytes()==b'abcdef'
    with pytest.raises(Fault):s.chunk(1000,u,6,base64.b64encode(b'x').decode())

@pytest.mark.parametrize('bad',['../x','/tmp/x','a//b','a/./b','a\\b','a\0b'])
def test_source_paths_and_pinning(tmp_path,bad):
    s=Sources(tmp_path);sources=[{'source_key':'main','origin':{'provider':'new-provider','reference':'thing','revision':'1'}}]
    t=s.create(1000,sources,'test-create-00000001')['source_set_id']
    with pytest.raises(Fault):s.append(1000,t,0,[{'file_id':'a','source_key':'main','path':bad,'encoded_bytes':0}],'test-invalid-000001')


def test_empty_file_and_digest_failure(tmp_path):
    s=Sources(tmp_path);t,f=source(s,data=b'');u=s.begin(1000,t,'weights','test-begin-00000001')['upload_id']
    with pytest.raises(Fault):s.commit(1000,u,0,'0'*64,'test-commit-bad001')
    assert s.commit(1000,u,0,f['upstream_sha256'],'test-commit-good01')['state']=='VERIFIED'


def test_changed_inventory_or_operation_rejected(tmp_path):
    s=Sources(tmp_path);t,f=source(s)
    with pytest.raises(Fault):s.append(1000,t,1,[f],'test-append-000001')
    with pytest.raises(Fault):s.create(1000,[{'source_key':'other','origin':{'provider':'local','reference':'x','revision':'1'}}],'test-create-00000001')


def fake_model(tmp_path):
    root=tmp_path/'author';root.mkdir();(root/'onnx').mkdir();(root/'onnx/model.onnx').write_bytes(b'test-network-fixture')
    files=[{'path':'onnx/model.onnx','size':20,'sha256':hashlib.sha256(b'test-network-fixture').hexdigest()}]
    contract={'version':2,'task':'scoring','recipe':'siglip2.v1','settings':{},'processor_assets':[],'source_networks':[]}
    mid=digest('natural-model-v1',contract);aid=digest('natural-artifact-v1',files)
    execution={'execution_id':'sha256:'+'a'*64,'model_id':mid,'artifact_id':aid,'implementation':{'fixture':True}}
    return {'model_id':mid,'artifact_id':aid,'task':'scoring','recipe':'siglip2.v1','contract':contract,'artifact_manifest':files,'artifact_path':str(root),'networks':{'model':'onnx/model.onnx'},'source':{'repository':'fixture','revision':'1'},'variants':[{'execution':execution,'certified':True}]}


def test_json_package_is_immutable_independent_of_author(tmp_path):
    model=fake_model(tmp_path);store=Packages(tmp_path/'store');prepared=store.seal(1000,model)
    model_path=store.path(prepared['package_id'])/'model.json';manifest=read(model_path)
    assert 'artifact_path' not in manifest and manifest['files'][0]['path']=='onnx/model.onnx'
    (Path(model['artifact_path'])/'onnx/model.onnx').write_bytes(b'changed')
    assert (model_path.parent/'onnx/model.onnx').read_bytes()==b'test-network-fixture'
    loaded=store.load(prepared['package_id'],store.prepared(1000,prepared['prepared_id'])['certificate_ids'])
    assert loaded['model_id']==model['model_id']
    with pytest.raises(Fault):store.prepared(1001,prepared['prepared_id'])


def test_atomic_catalogue_name_conflict_restart_and_idempotence(tmp_path):
    model=fake_model(tmp_path);root=tmp_path/'store';cat=CompactCatalogue(root);prepared=cat.store.seal(1000,model)
    result=cat.publish(1000,prepared['prepared_id'],'score',{},None,'test-register-00001')
    assert result['caller_access']
    assert cat.publish(1000,prepared['prepared_id'],'score',{},None,'test-register-00001')==result
    snap=read(root/'catalogue.json');assert snap['generation']==2 and 'contract' not in json.dumps(snap)
    restarted=CompactCatalogue(root);assert restarted.resolve(1000,'score')['package_id']==prepared['package_id']
    with pytest.raises(Fault):restarted.resolve(1001,'score')
    with pytest.raises(Fault):cat.publish(1000,prepared['prepared_id'],'score',{'device':'cpu'},None,'test-register-00002')
    changed=cat.publish(1000,prepared['prepared_id'],'score',{'device':'cpu'},snap['names']['score'],'test-register-00003')
    assert changed['catalogue_generation']==3


def test_corrupt_manifest_detected_at_read(tmp_path):
    model=fake_model(tmp_path);store=Packages(tmp_path/'store');p=store.seal(1000,model)
    path=store.path(p['package_id'])/'model.json';path.chmod(0o600);doc=read(path);doc['contract']['evil']=True;path.write_text(json.dumps(doc))
    with pytest.raises(Fault):store.load(p['package_id'])


def test_release_retry_and_abort_reclaim_survive_restart(tmp_path):
    s=Sources(tmp_path);token,f=source(s);u=s.begin(1000,token,'weights','test-begin-00000001')['upload_id']
    s.chunk(1000,u,0,base64.b64encode(b'abc').decode())
    result=s.abort(1000,u,'test-abort-00000001');assert result['disk_reclaimed']
    s=Sources(tmp_path);assert s.abort(1000,u,'test-abort-00000001')==result
    with pytest.raises(Fault):s.chunk(1000,u,0,base64.b64encode(b'abc').decode())
    result=s.release(1000,token,'test-release-000001')
    assert Sources(tmp_path).release(1000,token,'test-release-000001')==result
    with pytest.raises(Fault):s.describe(1000,token)
    with pytest.raises(Fault):s.release(1001,token,'test-release-000001')


def test_corrupt_package_isolated_and_exact_names_keep_package(tmp_path):
    model=fake_model(tmp_path);cat=CompactCatalogue(tmp_path/'store')
    first=cat.store.seal(1000,model);cat.publish(1000,first['prepared_id'],'first',{},None,'test-first-0000001')
    model['provenance']=[{'provider':'another-manager','reference':'model','revision':'1'}]
    second=cat.store.seal(1000,model);cat.publish(1000,second['prepared_id'],'second',{},None,'test-second-000001')
    assert first['model_id']==second['model_id'] and first['package_id']!=second['package_id']
    assert cat.resolve(1000,'first')['package_id']==first['package_id']
    assert cat.resolve(1000,'second')['package_id']==second['package_id']
    cat.store.release(1000,first['prepared_id'],'test-release-00001')
    assert cat.resolve(1000,'first')['package_id']==first['package_id']
    (cat.store.path(first['package_id'])/'model.json').unlink()
    restarted=CompactCatalogue(tmp_path/'store')
    with pytest.raises(Fault):restarted.resolve(1000,'first')
    assert restarted.resolve(1000,'second')['package_id']==second['package_id']
    assert restarted.resolve(1000,model['model_id'])['package_id']==second['package_id']
    assert next(r for r in restarted.summaries(1000) if r['name']=='first')['runtime_state']=='UNAVAILABLE'


def test_import_rejects_processor_recipe_mismatching_the_semantic_identity(tmp_path):
    from system_inference.appliance.v4.import_worker import inspect
    from system_inference.appliance.v4.packages import manifest_for

    model = fake_model(tmp_path)
    manifest = manifest_for(model)
    manifest['recipe']['id'] = 'siglip2-pillow.v1'
    folder = Path(model['artifact_path'])
    (folder / 'model.json').write_text(json.dumps(manifest))
    with pytest.raises(Fault, match='semantic contract'):
        inspect(folder)


def test_tensor_signature_is_local_certificate_evidence(tmp_path):
    from system_inference.appliance.graph_contracts import model_contracts

    model = fake_model(tmp_path)
    store = Packages(tmp_path / 'store')
    old = store.seal(1000, model)
    spec = {'dtype': 'float32', 'shape': ['batch', 2]}
    contract = {'inputs': {'x': spec}, 'outputs': {'y': spec}, 'input_shape_limits': [{'x': [1, 2]}]}
    model['variants'][0]['evidence'] = {'tensor_graphs': {'model': {
        **contract, 'path': model['networks']['model'], 'sha256': model['artifact_manifest'][0]['sha256']}}}
    new = store.seal(1000, model)
    assert new['package_id'] == old['package_id']
    for prepared, expected in ((new, {'model': contract}), (old, {})):
        certs = store.prepared(1000, prepared['prepared_id'])['certificate_ids']
        assert model_contracts(store.load(prepared['package_id'], certs)) == expected

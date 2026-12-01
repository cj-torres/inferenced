import asyncio
import json
from types import SimpleNamespace
import pytest
from system_inference.appliance.catalogue import Catalogue
from system_inference.appliance.publication import Publication
from system_inference.appliance.registration import RegistrationJobs
from system_inference.protocol import Fault


def test_preview_activation_conflict_and_durable_retry(tmp_path):
    store=Catalogue(tmp_path/'catalogue.json')
    old={'model_id':'sha256:'+'a'*64,'state':'APPROVED','task':'embedding'}
    new={**old,'model_id':'sha256:'+'b'*64}
    store.commit(1000,'search',old,defaults={'device':'cpu'})
    api=SimpleNamespace(options={'state_dir':str(tmp_path)},catalogue=store,model=store.resolve)
    publisher=Publication(api)
    job=SimpleNamespace(metadata={'publish_mode':'preview','previous_model_id':old['model_id']})
    result=publisher.publish(1000,{'name':'search','defaults':{'device':'gpu'}},new,job)
    assert store.resolve(1000,'search')==old
    with pytest.raises(Fault):publisher.activate(1001,result['proposal_id'],store.generation)
    with pytest.raises(Fault):publisher.activate(1000,result['proposal_id'],store.generation+1)
    activated=publisher.activate(1000,result['proposal_id'],store.generation)
    assert activated['activated'] and store.resolve(1000,'search')==new
    assert store.resolve(1000,old['model_id'])==old
    assert store.document['name_defaults']['search']=={'device':'gpu'}
    # Simulate a crash after atomic catalogue commit but before proposal ack.
    path=tmp_path/'proposals'/(result['proposal_id']+'.json');value=json.loads(path.read_text());value['activated']=False;path.write_text(json.dumps(value))
    assert Publication(api).activate(1000,result['proposal_id'],result['catalogue_generation'])['idempotent']


def test_registration_idempotency_survives_restart(tmp_path):
    async def run():
        store=RegistrationJobs(tmp_path)
        async def operation(job):return {'registered':True}
        first=store.submit(1000,'request-12345678',{'recipe':'one'},operation)
        await store.records[first['job_id']].task
        await store.close()
        restored=RegistrationJobs(tmp_path)
        repeated=restored.submit(1000,'request-12345678',{'recipe':'one'},operation)
        assert repeated['job_id']==first['job_id'] and repeated['state']=='SUCCEEDED'
        with pytest.raises(Fault):restored.submit(1000,'request-12345678',{'recipe':'changed'},operation)
        assert restored.submit(1001,'request-12345678',{'recipe':'one'},operation)['job_id']!=first['job_id']
        await restored.close()
    asyncio.run(run())

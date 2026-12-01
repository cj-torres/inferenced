import asyncio
import base64
import hashlib
import json
import os
import time
import pytest
from system_inference.protocol import Fault
from system_inference.appliance.inputs import Inputs
from system_inference.appliance.jobs import Jobs,Deduplication
from system_inference.appliance.catalogue import Catalogue
from system_inference.appliance.validation import request


def test_upload_ownership_retry_integrity_and_job_reference(tmp_path):
    store=Inputs(tmp_path)
    blob=store.begin(1000,3,'audio/wav')['blob_id']
    with pytest.raises(Fault):store.owned(1001,blob)
    encoded=base64.b64encode(b'abc').decode()
    assert store.chunk(1000,blob,0,encoded)['offset']==3
    assert store.chunk(1000,blob,0,encoded)['offset']==3
    with pytest.raises(Fault):store.chunk(1000,blob,0,base64.b64encode(b'def').decode())
    with pytest.raises(Fault):store.commit(1000,blob,3,'0'*64)
    store.commit(1000,blob,3,hashlib.sha256(b'abc').hexdigest())
    store.retain(1000,[blob],'j-test')
    assert store.release(1000,blob)['retained_by_jobs']
    with pytest.raises(Fault):store.retain(1000,[blob],'another-job')
    assert store.owned(1000,blob,committed=True,job_id='j-test').path.read_bytes()==b'abc'
    store.finish_job('j-test')
    with pytest.raises(Fault):store.owned(1000,blob)


def test_encoded_quotas_and_expiry(tmp_path):
    store=Inputs(tmp_path,blob_limit=8,uid_limit=10,total_limit=16,uid_count=2)
    first=store.begin(1,6,'x')['blob_id']
    with pytest.raises(Fault):store.begin(1,6,'x')
    store.begin(2,8,'x')
    with pytest.raises(Fault):store.begin(3,3,'x')
    store.blobs[first].expires=time.monotonic()-1
    store.expire();store.begin(1,6,'x')
    store.close();assert not list(tmp_path.iterdir())


def test_mutation_retry_does_not_double_admit():
    d=Deduplication();values=[]
    def call():values.append(1);return {'value':len(values)}
    args={'model':'test'}
    assert d.call(1,'load','a'*16,args,call)==d.call(1,'load','a'*16,args,call)
    assert len(values)==1
    with pytest.raises(Fault):d.call(1,'load','a'*16,{'model':'different'},call)
    assert d.call(2,'load','a'*16,args,call)=={'value':2}


def test_jobs_survive_connection_and_enforce_uid_deadline_cancel():
    async def check():
        jobs=Jobs(per_uid=2,total=3)
        async def work(job):await asyncio.sleep(.03);return {'answer':42}
        good=jobs.create(1,'test',1000,work)
        with pytest.raises(Fault):jobs.owned(2,good.id)
        await good.task
        assert good.state=='SUCCEEDED' and good.result=={'answer':42}
        late=jobs.create(1,'test',1,work);await late.task
        assert late.state=='DEADLINE_EXCEEDED'
        cancelled=jobs.create(1,'test',1000,work)
        await asyncio.sleep(0);jobs.cancel(1,cancelled.id);await cancelled.task
        assert cancelled.state=='CANCELLED'
        cleaned=[]
        immediate=jobs.create(1,'test',1000,work,cleanup=cleaned.append)
        jobs.cancel(1,immediate.id)
        await asyncio.gather(immediate.task,return_exceptions=True)
        assert immediate.state=='CANCELLED' and cleaned==[immediate.id]
        jobs.release(1,good.id);assert good.result is None
        await jobs.close()
    asyncio.run(check())


def test_catalogue_atomic_names_and_caller_grants(tmp_path):
    store=Catalogue(tmp_path/'catalogue.json');mid='sha256:'+'a'*64
    model={'model_id':mid,'state':'APPROVED','task':'embedding'}
    result=store.commit(1000,'example',model)
    assert result['caller_access'] and store.resolve(1000,'example')==model
    with pytest.raises(Fault):store.resolve(1001,'example')
    generation=store.generation
    assert store.commit(1000,'example',model)['idempotent'] and store.generation==generation
    other=model|{'model_id':'sha256:'+'b'*64}
    with pytest.raises(Fault):store.commit(1000,'example',other)
    (tmp_path/'catalogue.json').write_text('{broken')
    store.refresh();assert store.error and store.resolve(1000,'example')==model


def test_natural_input_time_and_transcription_semantics():
    value={'schema_version':1,'model':'speech','task':'transcription','input':{'items':[{'parts':[{'type':'audio','blob_id':'b_'+'a'*24,'range':{'start_seconds':3,'end_seconds':2}}]}]}}
    with pytest.raises(Fault):request(value)
    value['input']['items'][0]['parts'][0]['range']={'start_seconds':0,'end_seconds':2}
    request(value)
    value['input']['items'][0]['parts'].append({'type':'text','text':'extra'})
    with pytest.raises(Fault):request(value)

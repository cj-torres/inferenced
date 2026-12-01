import asyncio
import json
import time
import pytest
from system_inference.appliance.registration import RegistrationJobs
from system_inference.protocol import Fault


def test_durable_registration_restart_and_resume(tmp_path):
    async def run():
        store=RegistrationJobs(tmp_path)
        async def operation(job):
            job.phase('DOWNLOADING')
            job.metadata['pinned_source']={'repository':'publisher/checkpoint','revision':'a'*40}
            job.phase('RESOLVED')
            await asyncio.sleep(10)
        recipe={'schema_version':1,'name':'example','source':{'repository':'publisher/checkpoint'}}
        job=store.create(1000,'registration',60000,operation,metadata={'recipe':recipe})
        await asyncio.sleep(.01)
        saved=json.loads((tmp_path/(job.id+'.json')).read_text())
        assert saved['state']=='RESOLVED' and saved['metadata']['pinned_source']['revision']=='a'*40
        # Simulate restart from bytes captured during active work, without
        # rewriting that evidence to a graceful cancellation first.
        await store.close()
        (tmp_path/(job.id+'.json')).write_text(json.dumps(saved))
        restarted=RegistrationJobs(tmp_path)
        recovered=restarted.owned(1000,job.id)
        assert recovered.error['code']=='REGISTRATION_INTERRUPTED'
        with pytest.raises(Fault):restarted.owned(1001,job.id)
        async def resume(job):return {'registered':True,'pinned':job.metadata['pinned_source']}
        restarted.resume(1000,job.id,resume)
        await restarted.records[job.id].task
        assert restarted.records[job.id].state=='SUCCEEDED'
        assert restarted.records[job.id].result['pinned']['revision']=='a'*40
        reopened=RegistrationJobs(tmp_path)
        assert reopened.owned(1000,job.id).result['registered']
        await restarted.close();await reopened.close()
    asyncio.run(run())


def test_resume_revision_clears_old_pin_and_retains_job_identity(tmp_path):
    async def run():
        store=RegistrationJobs(tmp_path)
        async def fail(job):raise Fault('NEEDS_INPUT','Select task')
        recipe={'schema_version':1,'name':'example','source':{'repository':'publisher/checkpoint'}}
        job=store.create(1000,'registration',60000,fail,metadata={'recipe':recipe,'pinned_source':{'repository':'publisher/checkpoint','revision':'a'*40},'required_fields':['task']})
        await job.task
        async def resumed(job):return {'old_pin_absent':'pinned_source' not in job.metadata,'revision':job.metadata['recipe']['source']['revision']}
        state=store.resume(1000,job.id,resumed,{'source.revision':'b'*40})
        await job.task
        assert state['job_id']==job.id and job.result['old_pin_absent']
        assert job.result['revision']=='b'*40 and 'required_fields' not in job.metadata
        await store.close()
    asyncio.run(run())

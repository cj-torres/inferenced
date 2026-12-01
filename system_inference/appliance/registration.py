"""Durable operator registration jobs and atomic certified package publication."""
from __future__ import annotations
import asyncio
import copy
import json
from pathlib import Path
import time
from ..protocol import Fault
from .jobs import Job,Jobs,TERMINAL
from .catalogue import atomic_json
from ..registry import canonical
import hashlib
from .hub import resolve
from .execution import check_model


class RegistrationJobs(Jobs):
    def __init__(self,root):
        super().__init__(per_uid=2,total=4)
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True,mode=0o700)
        for path in self.root.glob('j_*.json'):
            if path.is_symlink() or path.stat().st_size>1024**2:raise Fault('PROFILE_MISMATCH','Invalid registration journal')
            saved=json.loads(path.read_text())
            job=Job(saved['id'],saved['uid'],'registration',time.monotonic())
            job.metadata=saved['metadata'];job.result=saved['result'];job.error=saved['error'];job.revision=saved['revision']+1
            job.state=saved['state'];job.completed=time.monotonic();job.released=saved.get('released',False)
            if job.state not in TERMINAL:
                job.state='FAILED';job.error={'code':'REGISTRATION_INTERRUPTED','stage':saved['state'],'message':'Resume registration from its pinned recipe','retryable':True}
            self.records[job.id]=job
            self.persist(job)

    def persist(self,job):
        atomic_json(self.root/(job.id+'.json'),{'version':1,'id':job.id,'uid':job.uid,'state':job.state,'revision':job.revision,
                    'metadata':job.metadata,'result':job.result,'error':job.error,'released':job.released,'updated':time.time()})

    def create(self,uid,kind,timeout_ms,operation,*,metadata=None,cleanup=None):
        job=super().create(uid,kind,timeout_ms,operation,metadata=metadata,cleanup=cleanup)
        job.on_change=lambda:self.persist(job)
        self.persist(job)
        job.task.add_done_callback(lambda task:self.persist(job))
        return job

    def submit(self,uid,key,arguments,operation,*,metadata=None):
        # Persistent operation identity survives broker restart. Inference
        # deduplication remains epoch-scoped and is never replayed here.
        from .jobs import Deduplication
        fingerprint=hashlib.sha256(canonical(arguments)).hexdigest()
        Deduplication().call(uid,'registration',key,arguments,lambda:None)
        for job in self.records.values():
            if job.uid==uid and job.metadata.get('idempotency_key')==key:
                if job.metadata.get('arguments_sha256')!=fingerprint:raise Fault('PROTOCOL_ERROR','Idempotency key was reused with changed arguments')
                return job.public()
        if len(self.records)>=1024 or sum(j.uid==uid for j in self.records.values())>=256:raise Fault('RESOURCE_EXHAUSTED','Release old registration jobs before adding more')
        return self.create(uid,'registration',7200000,operation,metadata={**(metadata or {}),'idempotency_key':key,'arguments_sha256':fingerprint}).public()

    def expire(self):
        # Durable registrations are retained until explicitly released. Their
        # admission count remains bounded independently of inference results.
        for token,job in list(self.records.items()):
            if job.released and job.state in TERMINAL:
                self.records.pop(token);(self.root/(token+'.json')).unlink(missing_ok=True)

    def release(self,uid,token):
        result=super().release(uid,token)
        if token in self.records:self.persist(self.records[token])
        return result

    def resume(self,uid,token,operation,changes=None):
        job=self.owned(uid,token)
        if job.state not in TERMINAL:raise Fault('RESOURCE_EXHAUSTED','Registration is already running')
        active=[j for j in self.records.values() if j.state not in TERMINAL]
        if len(active)>=self.total or sum(j.uid==uid for j in active)>=self.per_uid:raise Fault('RESOURCE_EXHAUSTED','Registration quota exceeded')
        recipe=copy.deepcopy(job.metadata['recipe'])
        if changes:
            allowed={'task','source.revision'}
            if set(changes)-allowed:raise Fault('NEEDS_ADAPTER','Only unresolved task or source revision can be resumed directly; use a recipe for semantic changes')
            for key,value in changes.items():
                if key=='task':recipe['task']=value
                else:recipe['source']['revision']=value
        from .validation import validate
        validate(recipe,'model-recipe.schema.json')
        if changes and 'source.revision' in changes:
            job.metadata.pop('pinned_source',None)
        job.metadata.pop('required_fields',None)
        job.metadata['recipe']=recipe;job.completed=None;job.state='QUEUED';job.error=None;job.result=None
        job.deadline=time.monotonic()+7200;job.cancelled=asyncio.Event();job.revision+=1
        job.task=asyncio.create_task(self._run(job,operation,None))
        job.on_change=lambda:self.persist(job)
        job.task.add_done_callback(lambda task:self._finish(job,None))
        job.task.add_done_callback(lambda task:self.persist(job))
        self.persist(job)
        return job.public()


async def register(pool,uid,recipe,job):
    source=recipe.get('source')
    if not source:raise Fault('NEEDS_INPUT','A Hugging Face source is required')
    pinned=job.metadata.get('pinned_source')
    if not pinned:
        from .stages import run
        directory=Path(pool.api.options['state_dir']).resolve()/'resolutions'/job.id
        directory.mkdir(parents=True,exist_ok=True,mode=0o700)
        arguments=['--repository',source['repository'],'--output',directory/'source.json']
        if source.get('revision'):arguments+=['--revision',source['revision']]
        await run(pool,job,'system_inference.appliance.resolve_command',arguments,runtime=pool.runtime,memory_bytes=512*1024**2,write_dirs=[directory],network=True)
        info=json.loads((directory/'source.json').read_text())
        if 'error' in info:
            error=info['error'];job.metadata['required_fields']=error['required_fields'];job.phase('NEEDS_INPUT' if error['code']=='NEEDS_INPUT' else 'RESOLVING')
            raise Fault(error['code'],error['message'],error['retryable'])
        pinned={'repository':info['repository'],'revision':info['revision']}
        job.metadata['pinned_source']=pinned
        job.phase('RESOLVED')
    prepared=pool.api.options.get('prepared_packages')
    matches=[]
    if prepared:
        for path in sorted(Path(prepared).glob('*.json'),key=lambda p:p.stat().st_mtime):
            if path.is_symlink() or path.stat().st_size>8*1024**2:continue
            record=json.loads(path.read_text())
            if record.get('source')==pinned and (not recipe.get('task') or record.get('task')==recipe['task']):matches.append(record)
    merged={}
    for model in matches:
        if model['model_id'] in merged:
            prior=merged[model['model_id']]
            if model.get('artifact_id')!=prior.get('artifact_id'):raise Fault('NEEDS_INPUT','Checkpoint has multiple executable artifact sets; select a prepared execution package')
            variants={v['execution']['execution_id']:v for v in prior.get('variants',[])}
            variants.update({v['execution']['execution_id']:v for v in model.get('variants',[])})
            model['variants']=list(variants.values())
        merged[model['model_id']]=model
    matches=list(merged.values())
    if len(matches)>1:
        job.metadata['required_fields']=['task'];job.phase('NEEDS_INPUT')
        raise Fault('NEEDS_INPUT','Select one available task for this checkpoint')
    if not matches:
        raise Fault('UNSUPPORTED_CAPABILITY','Use offline packages.plan/prepare and registration.commit')
        model=await prepare(pool,recipe,pinned,job)
    else:model=matches[0]
    if recipe.get('overrides') or recipe.get('components'):
        raise Fault('NEEDS_ADAPTER','Requested processor changes require a separately prepared compatibility certificate')
    if recipe.get('recipe',model['recipe'])!=model['recipe']:raise Fault('NEEDS_ADAPTER','Requested recipe differs from checkpoint compatibility recipe')
    if not model.get('variants') or not all(v.get('certified') for v in model['variants']):raise Fault('NOT_CERTIFIED','Package has no certified execution')
    job.phase('VALIDATING')
    await asyncio.to_thread(check_model,model)
    job.phase('COMMITTING')
    return pool.api.publish(uid,recipe,model,job)

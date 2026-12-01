"""Durable offline preparation jobs with restart-safe operation identities."""
import asyncio,hashlib,time
from pathlib import Path
from ..jobs import Jobs,Job,TERMINAL
from .common import *

class PreparationJobs(Jobs):
    def __init__(self,root):
        super().__init__(per_uid=1,total=2);self.root=Path(root)/'journals/preparation';self.root.mkdir(parents=True,exist_ok=True,mode=0o700)
        for path in self.root.glob('j_*.json'):
            d=read(path,4*1024**2);j=Job(d['id'],d['uid'],d['kind'],time.monotonic()+max(0,d['expires_at']-time.time()))
            j.metadata=d['metadata'];j.result=d['result'];j.error=d['error'];j.state=d['state'];j.revision=d['revision']+1;j.completed=time.monotonic();j.released=d.get('released',False)
            if j.state not in TERMINAL:j.state='FAILED';j.error={'code':'INTERRUPTED','stage':d['state'],'message':'Preparation interrupted; resume the owned job','retryable':True}
            if j.released:
                j.metadata.setdefault('released_at', time.time())
            self.records[j.id]=j;self.persist(j)

    def persist(self,j):
        atomic_json(self.root/(j.id+'.json'),{'id':j.id,'uid':j.uid,'kind':j.kind,'expires_at':time.time()+j.deadline-time.monotonic(),'state':j.state,'revision':j.revision,'metadata':j.metadata,'result':j.result,'error':j.error,'released':j.released})

    def submit(self,uid,kind,key,args,fn):
        operation(key);fingerprint=hashlib.sha256(canonical(args)).hexdigest()
        for j in self.records.values():
            if j.uid==uid and j.metadata['idempotency_key']==key:
                if j.metadata['fingerprint']!=fingerprint:raise Fault('PROTOCOL_ERROR','Preparation operation key reused')
                return j.public()
        j=self.create(uid,kind,args.get('timeout_ms',args.get('request',{}).get('timeout_ms',7200000)),fn,
                      metadata={'idempotency_key':key,'fingerprint':fingerprint,'operation':args})
        j.on_change=lambda:self.persist(j);self.persist(j);j.task.add_done_callback(lambda t:self.persist(j));return j.public()

    def check_record_capacity(self, uid):
        retained = [j for j in self.records.values() if not j.released]
        if len(retained) >= 512 or sum(j.uid == uid for j in retained) >= 64:
            raise Fault('RESOURCE_EXHAUSTED', 'Release completed preparation jobs before submitting more')
        if len(self.records) >= 8192 or sum(j.uid == uid for j in self.records.values()) >= 1024:
            raise Fault('RESOURCE_EXHAUSTED', 'Released job deduplication journal is full for the retention period')

    def expire(self):
        cutoff = time.time() - 7 * 86400
        for token, job in list(self.records.items()):
            if job.released and job.metadata.get('released_at', float('inf')) < cutoff:
                (self.root / (token + '.json')).unlink(missing_ok=True)
                self.records.pop(token)


    def resume(self,uid,token,key,fn):
        operation(key);j=self.owned(uid,token)
        resumes=j.metadata.setdefault('resume_keys',{})
        if key in resumes:return resumes[key]
        if j.released:raise Fault('STALE_HANDLE','Preparation was released')
        if j.state not in TERMINAL or j.state=='SUCCEEDED':return j.public()
        if j.deadline<=time.monotonic():raise Fault('DEADLINE_EXCEEDED','Original preparation deadline expired; deliberately submit a new job')
        if len(resumes)>=32:raise Fault('RESOURCE_EXHAUSTED','Resume journal quota exceeded')
        active=[x for x in self.records.values() if x.state not in TERMINAL]
        if self.closed or len(active)>=self.total or sum(x.uid==uid for x in active)>=self.per_uid:raise Fault('RESOURCE_EXHAUSTED','Active preparation quota exceeded',True)
        # A fresh attempt directory prevents failed partial exports being
        # mistaken for complete results; original immutable inputs are retained.
        j.metadata['attempt']=j.metadata.get('attempt',0)+1
        j.state='QUEUED';j.revision+=1;j.error=None;j.result=None;j.completed=None;j.cancelled.clear()
        j.on_change=lambda:self.persist(j)
        result=j.public();resumes[key]={k:v for k,v in result.items() if k!='resume_keys'}
        self.persist(j);j.changed.set();j.task=asyncio.create_task(self._run(j,fn,None))
        j.task.add_done_callback(lambda t:(self._finish(j,None),self.persist(j)))
        return resumes[key]

    def release(self,uid,token):
        result = super().release(uid, token)
        job = self.owned(uid, token)
        if job.released:
            # Original operation identity remains replayable across restarts.
            # Explicit release clears the result and frees its retention slot.
            job.metadata.setdefault('released_at', time.time())
        self.persist(job)
        return result

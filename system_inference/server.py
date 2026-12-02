"""Local supervisor: authenticated leases, shared isolated workers and bounded queues."""
import asyncio
import collections
import contextlib
import contextvars
import dataclasses
import json
import logging
import logging.handlers
import math
import os
import pathlib
import secrets
import signal
import socket
import stat
import struct
import sys
import time
from .config import load_config
from .protocol import Fault, encode, receive, validate_request
from .registry import Registry
from .resources import WorkerResources
from .hardware import discover, choose, process_memory
from .registry import digest
from .measurements import Measurements
from .worker_launch import code_mount, module_command

MiB=1024*1024
SELECTION=contextvars.ContextVar("broker_selection",default=None)

def convert_error(e):
    if isinstance(e,Fault):return e
    if hasattr(e,'code'):return Fault(e.code,getattr(e,'message',e.code),getattr(e,'retryable',False))
    return Fault('WORKER_FAILED','Operation failed safely',True)

@dataclasses.dataclass
class Lease:
    token:str
    conn:object
    session:object
    service_class:str
    expiry:float

@dataclasses.dataclass
class Job:
    uid:int
    request_id:str
    texts:list
    purpose:str
    service_class:str
    deadline:float
    future:object
    cancelled:object
    size:int
    queued_at:float
    offset:int=0
    vectors:list=dataclasses.field(default_factory=list)
    counts:list=dataclasses.field(default_factory=list)
    truncated:list=dataclasses.field(default_factory=list)
    inference_ms:float=0
    tensors:object=None

class SafeLogHandler(logging.handlers.RotatingFileHandler):
    def __init__(self,owner,*a,**kw):self.owner=owner;super().__init__(*a,**kw)
    def handleError(self,record):self.owner.logging_degraded=True

def descendant_rss(pid):
    seen=set();pending=[pid];total=0
    while pending and len(seen)<256:
        child=pending.pop()
        if child in seen:continue
        seen.add(child)
        try:
            fields=dict(line.split(':',1) for line in pathlib.Path('/proc/'+str(child)+'/status').read_text().splitlines() if ':' in line)
            total+=int(fields.get('VmRSS','0').split()[0])*1024
            pending.extend(int(x) for x in pathlib.Path('/proc/'+str(child)+'/task/'+str(child)+'/children').read_text().split())
        except (OSError,ValueError):pass
    return total

def descendant_pids(pid):
    seen=set();pending=[pid]
    while pending and len(seen)<256:
        child=pending.pop()
        if child in seen:continue
        seen.add(child)
        try:pending.extend(int(x) for x in pathlib.Path('/proc/'+str(child)+'/task/'+str(child)+'/children').read_text().split())
        except (OSError,ValueError):pass
    return seen

class Worker:
    def __init__(self,server,profile):
        self.server=server;self.profile=profile;self.proc=None;self.ready=None;self.resource=None;self.memory_peak=0;self.usage={};self.reclamation_pending=False
        self.device_reclamation_pending=False;self.device_pids=set();self.device_memory_current=None;self.device_memory_peak=0
        self.state='LOADING';self.last_used=time.monotonic();self.running=None
        self.queues={'interactive':collections.deque(),'background':collections.deque()}
        self.event=asyncio.Event();self.runner=None;self.interactive_count=0;self.last_uid={};self.lease_count=0
    async def start(self):
        load_started=time.monotonic()
        cfg=self.server.config;entry=getattr(self, 'entry', None) or self.server.registry.get(self.profile)
        self.entry=entry
        runtime=cfg.get('provider_runtimes',{}).get(entry['execution']['provider'],{'python':cfg['runtime_python'],'roots':cfg['runtime_roots']})
        command=[cfg.get('sandbox_helper','/usr/bin/bwrap'),'--unshare-user','--unshare-pid','--unshare-net','--unshare-ipc','--unshare-uts','--die-with-parent','--new-session','--clearenv','--proc','/proc','--dev','/dev','--tmpfs','/tmp','--dir','/run']
        roots=['/usr','/lib','/lib64',*runtime['roots'],entry['bundle_path']]
        mounted=[]
        for r in roots:
            if r in mounted or not os.path.exists(r):continue
            command += ['--ro-bind',r,r];mounted.append(r)
        command += [*code_mount(), '--ro-bind',cfg['registry_path'],cfg['registry_path'],'--ro-bind',str(pathlib.Path(__file__).parent/'data/machine-id'),'/etc/machine-id','--chdir','/tmp']
        for k,v in {'PATH':'/usr/bin:/bin','HOME':'/tmp','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'2','SYSTEM_INFERENCE_ISOLATED_WORKER':'1','SYSTEM_INFERENCE_HOST_UID':str(os.getuid())}.items():
            command += ['--setenv',k,v]
        from .backends import backend_for
        for mode,node in backend_for(entry['execution']).device_mounts(entry['execution']):
            if not os.path.exists(node):raise Fault('BACKEND_UNAVAILABLE','Certified device node unavailable')
            command += ['--dev-bind' if mode=='device' else '--ro-bind',node,node]
        command += [*module_command(runtime['python'], 'system_inference.worker'), '--registry',cfg['registry_path'],'--profile',self.profile,
                    '--execution-id',entry['certificate']['execution_id']]
        if cfg['production']:command += ['--production']
        self.resource=self.server.resources.reserve(self.profile+'-'+secrets.token_hex(8),entry['load_memory_bytes'],pids=64)
        # The child cannot import model/runtime code until its cgroup is attached.
        gate='import os,sys; gate=os.read(0,1); sys.exit(71) if gate!=b"1" else os.execv(sys.argv[1],sys.argv[1:])'
        try:
            self.proc=await asyncio.create_subprocess_exec(cfg['runtime_python'],'-I','-c',gate,*command,stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.DEVNULL,start_new_session=True)
            self.server.resources.attach(self.resource,self.proc.pid)
            self.proc.stdin.write(b'1');await self.proc.stdin.drain()
            async with asyncio.timeout(cfg['limits']['load_timeout_seconds']):
                ready=await receive(self.proc.stdout,4194304)
            if not isinstance(ready,dict) or ready.get('type')!='ready':
                err=ready.get('error',{}) if isinstance(ready,dict) else {}
                raise Fault(err.get('code','BACKEND_INCOMPATIBLE'),err.get('message','Worker failed validation'))
            for k in ('profile_id','bundle_id'):
                if ready.get(k)!=entry[k]:raise Fault('PROFILE_MISMATCH','Worker identity mismatch')
            expected=entry.get('certificate',{}).get('execution_id')
            if expected and ready.get('execution_id')!=expected: raise Fault('BACKEND_INCOMPATIBLE','Execution identity mismatch')
            if not isinstance(ready.get('execution_id'),str):raise Fault('BACKEND_INCOMPATIBLE','Missing execution identity')
            self.server.measurements.observe(entry['certificate']['execution_id'],'load',(time.monotonic()-load_started)*1000)
            self.last_used=time.monotonic()
            self.ready=ready;self.state='READY';self.runner=asyncio.create_task(self.loop())
            self.server.log.info('worker_ready profile=%s',self.profile)
        except BaseException:
            await self.kill();raise
        return self
    def choose(self):
        iq,bq=self.queues['interactive'],self.queues['background']
        bg_allowed=not self.server.background_paused
        cls='background' if bq and bg_allowed and (not iq or self.interactive_count>=4) else 'interactive'
        q=self.queues[cls]
        if not q:return None
        # Round-robin identity selection within a service class.
        for _ in range(len(q)):
            if q[0].uid!=self.last_uid.get(cls) or all(x.uid==q[0].uid for x in q):break
            q.rotate(-1)
        job=q.popleft();self.last_uid[cls]=job.uid
        self.interactive_count=self.interactive_count+1 if cls=='interactive' else 0
        return job
    async def loop(self):
        try:
            while self.state=='READY':
                job=self.choose()
                if job is None:
                    self.event.clear()
                    with contextlib.suppress(TimeoutError):await asyncio.wait_for(self.event.wait(),.25)
                    continue
                if job.cancelled.is_set() or job.future.done():
                    self.server.dequeue(job);continue
                self.running=job;requeued=False;runtime_reclaimed=False
                try:
                    if time.monotonic()>=job.deadline:raise Fault('DEADLINE_EXCEEDED','Queue deadline expired',True)
                    started=time.monotonic()
                    self.server.authorized(job.uid,self.profile,job.purpose,job.service_class)
                    body=({'id':job.request_id,'tensors':job.tensors} if job.tensors is not None else {'id':job.request_id,'texts':job.texts[job.offset:job.offset+8],'purpose':job.purpose})
                    self.proc.stdin.write(encode(body,262144));await self.proc.stdin.drain()
                    read=asyncio.create_task(receive(self.proc.stdout,4194304));cancel=asyncio.create_task(job.cancelled.wait())
                    try:
                        done,_=await asyncio.wait([read,cancel],timeout=max(0,job.deadline-time.monotonic()),return_when=asyncio.FIRST_COMPLETED)
                        if cancel in done or read not in done:
                            code='CANCELLED' if cancel in done else 'DEADLINE_EXCEEDED'
                            self.proc.stdin.write(encode({'cancel':job.request_id},262144));await self.proc.stdin.drain()
                            try:
                                reply=await asyncio.wait_for(asyncio.shield(read),self.server.config['limits'].get('cancel_grace_ms',500)/1000)
                                runtime_reclaimed=isinstance(reply,dict) and reply.get('id')==job.request_id and (reply.get('ok') is True or reply.get('error',{}).get('code')=='CANCELLED')
                            except Exception:pass
                            raise Fault(code,'Request cancelled or expired; runtime termination requested',code=='DEADLINE_EXCEEDED')
                        result=read.result()
                    finally:
                        for t in (read,cancel):
                            if not t.done():t.cancel()
                        await asyncio.gather(read,cancel,return_exceptions=True)
                    if result.get('id')!=job.request_id:raise Fault('WORKER_FAILED','Worker correlation mismatch')
                    if not result.get('ok'):
                        error=result.get('error',{});raise Fault(error.get('code','WORKER_FAILED'),error.get('message','Inference failed'),error.get('retryable',False))
                    data=result['data'];self.validate_result(data,body)
                    if job.tensors is None and max(data['token_counts'])<=32 and len(body['texts'])==(1 if job.service_class=='interactive' else 8):
                        self.server.measurements.observe(self.ready['execution_id'],job.service_class,(time.monotonic()-started)*1000)
                    if job.tensors is not None:
                        data.update(queue_ms=round((started-job.queued_at)*1000,3),inference_ms=round((time.monotonic()-started)*1000,3))
                        self.server.authorized(job.uid,self.profile,'run',job.service_class)
                        if not job.future.done():job.future.set_result(data)
                        continue
                    job.vectors.extend(data['vectors']);job.counts.extend(data['token_counts']);job.truncated.extend(data['truncated_tokens'])
                    job.offset+=len(body['texts']);job.inference_ms+=(time.monotonic()-started)*1000
                    if sum(job.counts)+sum(job.truncated)>8192:raise Fault('TOKEN_LIMIT','Aggregate token limit exceeded')
                    if job.offset<len(job.texts):
                        self.queues[job.service_class].append(job);self.event.set();requeued=True;continue
                    data.update(vectors=job.vectors,token_counts=job.counts,truncated_tokens=job.truncated,queue_ms=round((time.monotonic()-job.queued_at)*1000-job.inference_ms,3),inference_ms=round(job.inference_ms,3))
                    self.server.authorized(job.uid,self.profile,job.purpose,job.service_class)
                    if not job.future.done():job.future.set_result(data)
                except BaseException as e:
                    err=convert_error(e)
                    if not job.future.done():job.future.set_exception(err)
                    if (err.code in ('CANCELLED','DEADLINE_EXCEEDED') and not runtime_reclaimed) or err.code in ('WORKER_FAILED','PROTOCOL_ERROR','PROFILE_MISMATCH') or not self.proc or self.proc.returncode is not None:
                        await self.kill(from_runner=True);break
                finally:
                    if not requeued:self.server.dequeue(job)
                    self.running=None;self.last_used=time.monotonic()
        finally:
            for q in self.queues.values():
                while q:
                    job=q.popleft();self.server.dequeue(job)
                    if not job.future.done():job.future.set_exception(Fault('WORKER_FAILED','Worker unavailable',True))
    def validate_result(self,data,body):
        if not isinstance(data,dict):raise Fault('WORKER_FAILED','Invalid worker receipt')
        if 'tensors' in body:
            from .tensors import validate_tensors
            for key in ('profile_id','bundle_id','execution_id','task'):
                if data.get(key)!=self.ready.get(key):raise Fault('PROFILE_MISMATCH','Tensor receipt mismatch')
            validate_tensors(data.get('outputs'),self.entry['contract']['outputs'])
            return
        for key in ('profile_id','bundle_id','execution_id','dimension','dtype','normalization'):
            if data.get(key)!=self.ready.get(key):raise Fault('PROFILE_MISMATCH','Worker receipt identity mismatch')
        if data.get('purpose')!=body['purpose']:raise Fault('PROFILE_MISMATCH','Worker purpose mismatch')
        count=len(body['texts']);dim=self.ready['dimension']
        if type(dim) is not int or not 1<=dim<=4096:raise Fault('WORKER_FAILED','Invalid worker dimension')
        vectors=data.get('vectors')
        if not isinstance(vectors,list) or len(vectors)!=count:raise Fault('WORKER_FAILED','Invalid worker cardinality')
        for vector in vectors:
            if not isinstance(vector,list) or len(vector)!=dim or any(type(x) not in (int,float) or not math.isfinite(x) or abs(x)>3.402823466e38 for x in vector):raise Fault('WORKER_FAILED','Invalid worker vector')
            if self.ready['normalization']=='l2' and abs(math.sqrt(sum(x*x for x in vector))-1)>.001:raise Fault('WORKER_FAILED','Invalid vector norm')
        for key in ('token_counts','truncated_tokens'):
            values=data.get(key)
            if not isinstance(values,list) or len(values)!=count or any(type(x) is not int or not 0<=x<=262144 for x in values):raise Fault('WORKER_FAILED','Invalid token accounting')
    async def kill(self,from_runner=False,graceful=False):
        first_shutdown=self.state in ('READY','LOADING')
        self.state='UNLOADED' if graceful else 'FAILED'
        execution = getattr(self, 'entry', {}).get('execution', {})
        if first_shutdown and self.proc and execution.get('device', {}).get('type') == 'gpu':
            self.device_pids |= descendant_pids(self.proc.pid);self.device_reclamation_pending=True
        if self.resource and not self.resource.removed:
            with contextlib.suppress(Exception):self.server.resources.kill(self.resource)
        if self.proc and self.proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):os.killpg(self.proc.pid,signal.SIGKILL)
            with contextlib.suppress(Exception):await asyncio.wait_for(self.proc.wait(),3)
        if self.runner and not from_runner and self.runner is not asyncio.current_task():
            self.runner.cancel();await asyncio.gather(self.runner,return_exceptions=True)
        if self.resource and not self.resource.removed:
            self.reclamation_pending=True
            for _ in range(20):
                try:self.server.resources.remove(self.resource);self.reclamation_pending=False;break
                except Exception:
                    if self.resource.removed:self.reclamation_pending=False;break
                    await asyncio.sleep(.05)
        self.last_used=time.monotonic()

class Connection:
    def __init__(self,server,reader,writer,uid):
        self.server=server;self.reader=reader;self.writer=writer;self.uid=uid;self.tasks={};self.leases={};self.lock=asyncio.Lock();self.hello=False
    async def send(self,req,data=None,error=None,authority=None):
        value={'version':1,'request_id':req,'ok':error is None,'server_instance_id':self.server.instance,'registry_revision':self.server.registry.revision}
        value.update({'data':data} if error is None else {'error':error.public()})
        try:raw=encode(value)
        except Fault as e:
            value.pop('data',None);value.update(ok=False,error=e.public());raw=encode(value)
        async with self.lock:
            # A different response can hold this lock while an operator revokes
            # a profile. Recheck at the last boundary before bytes are written.
            if authority and error is None:
                method,p=authority
                if method in ('embed','run'):
                    lease=self.server.lease(self,p['lease'],p['profile_id'])
                    self.server.authorized(self.uid,p['profile_id'],p.get('purpose','run'),lease.service_class)
                elif method=='acquire':
                    self.server.lease(self,data['lease'],p['profile_id'])
                    self.server.authorized(self.uid,p['profile_id'],cls=p.get('service_class','interactive'))
                elif method=='renew':self.server.lease(self,p['lease'])
            self.writer.write(raw)
            await asyncio.wait_for(self.writer.drain(),5)
    async def handle(self,req):
        rid=req['request_id'];began=time.monotonic();outcome='SUCCEEDED'
        try:
            maximum=60000 if req['method'] in ('acquire','embed','run') else 10000
            if req['method']=='embed' and req['params']['purpose']=='query':maximum=10000
            deadline=began+min(req['timeout_ms'],maximum)/1000
            async with asyncio.timeout_at(deadline):data=await self.server.dispatch(self,req,deadline)
            if isinstance(data,dict):data.setdefault('total_ms',round((time.monotonic()-began)*1000,3))
            await self.send(rid,data,authority=(req['method'],req['params']))
        except TimeoutError:
            outcome='DEADLINE_EXCEEDED'
            await self.send(rid,error=Fault('DEADLINE_EXCEEDED','Request deadline expired',True))
        except asyncio.CancelledError:
            outcome='CANCELLED'
            if not self.writer.is_closing():
                with contextlib.suppress(Exception):await self.send(rid,error=Fault('CANCELLED','Request cancelled'))
        except Exception as e:
            outcome=convert_error(e).code
            with contextlib.suppress(Exception):await self.send(rid,error=convert_error(e))
        finally:
            self.server.observe(self.uid,req['method'],outcome,(time.monotonic()-began)*1000)
    def finished(self,rid,task):
        if self.tasks.get(rid) is task:self.tasks.pop(rid,None)
        self.server.request_counts[self.uid]-=1
    async def run(self):
        try:
            while True:
                req=await receive(self.reader)
                try:validate_request(req)
                except Fault as e:
                    rid=req.get('request_id') if isinstance(req,dict) else None
                    if isinstance(rid,str) and len(rid)<=96:await self.send(rid,error=e)
                    else:break
                    continue
                rid=req['request_id']
                if rid in self.tasks:raise Fault('PROTOCOL_ERROR','Duplicate outstanding request ID')
                if not self.hello and req['method']!='hello':await self.send(rid,error=Fault('PROTOCOL_ERROR','hello required'));continue
                if req['method']=='hello':self.hello=True
                # Cancellation must remain available even at request capacity.
                if req['method']=='cancel':
                    target=self.tasks.get(req['params']['request_id'])
                    if target:target.cancel()
                    await self.send(rid,{'state':'cancellation_requested' if target else 'already_terminal'});continue
                if self.server.request_counts[self.uid]>=self.server.config['limits']['requests_per_uid']:
                    await self.send(rid,error=Fault('QUEUE_FULL','Outstanding request limit reached',True));continue
                self.server.request_counts[self.uid]+=1
                task=asyncio.create_task(self.handle(req));self.tasks[rid]=task
                task.add_done_callback(lambda t,r=rid:self.finished(r,t))
        except (asyncio.IncompleteReadError,ConnectionError,TimeoutError,Fault):pass
        finally:
            tasks=list(self.tasks.values())
            for task in tasks:task.cancel()
            await asyncio.gather(*tasks,return_exceptions=True)
            for token in list(self.leases):self.server.release(self,token)
            self.writer.close()
            try:await asyncio.wait_for(self.writer.wait_closed(),1)
            except Exception:self.writer.transport.abort()
            self.server.connections.discard(self)

class Supervisor:
    def __init__(self,config):
        self.config=config;self.registry=Registry(config['registry_path'],production=config['production'])
        self.instance=secrets.token_hex(16);self.sessions={};self.loading={};self.lock=asyncio.Lock()
        self.devices=[];self.last_device_probe=0;self.device_probe=None
        self.connections=set();self.connection_tasks=set();self.request_counts=collections.Counter();self.queue_count=0;self.queue_bytes=0;self.queued_by_uid=collections.Counter()
        self.background_paused=False;self.load_sensor_available=False;self.registry_error=None;self.server=None;self.maintenance=None;self.closed=False
        self.resources=WorkerResources(config['production'],config['state_dir'],config['limits']['memory_bytes'])
        self.metrics={};self.logging_degraded=False;self.last_log_prune=0
        self._registry_stat=None;self.log=logging.getLogger('system_inference.'+self.instance)
        state=pathlib.Path(config['state_dir']);state.mkdir(parents=True,exist_ok=True,mode=0o700)
        st=state.lstat()
        if not stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode) or st.st_uid!=os.geteuid() or st.st_mode&0o077:raise Fault('UNAUTHORIZED','State must be private and owned by service identity')
        self.measurements=Measurements(state);self.last_measurement_save=0
        for p in state.glob('events.log*'):
            if p.is_symlink():raise Fault('UNAUTHORIZED','Invalid log path')
            try:
                if time.time()-p.stat().st_mtime>14*86400:p.unlink()
            except OSError:self.logging_degraded=True
        try:handler=SafeLogHandler(self,state/'events.log',maxBytes=32*MiB,backupCount=4)
        except OSError:self.logging_degraded=True;handler=logging.NullHandler()
        handler.setFormatter(logging.Formatter('%(asctime)sZ %(message)s'));handler.formatter.converter=time.gmtime
        self.log.addHandler(handler);self.log.setLevel(logging.INFO);self.log.propagate=False
    def observe(self,uid,method,outcome,duration_ms):
        value=self.metrics.setdefault(uid,{'calls':collections.Counter(),'outcomes':collections.Counter(),'durations':collections.deque(maxlen=1024)})
        value['calls'][method]+=1;value['outcomes'][outcome]+=1;value['durations'].append(duration_ms)
        self.log.info('call uid=%d method=%s outcome=%s duration_ms=%.3f',uid,method,outcome,duration_ms)
    def own_metrics(self,uid):
        m=self.metrics.get(uid,{});durations=sorted(m.get('durations',[]))
        def percentile(f):return round(durations[min(len(durations)-1,int((len(durations)-1)*f))],3) if durations else None
        return {'calls':dict(m.get('calls',{})),'outcomes':dict(m.get('outcomes',{})),'recent_latency_samples':len(durations),'p50_ms':percentile(.5),'p95_ms':percentile(.95)}
    def refresh_registry(self):
        try:
            p=pathlib.Path(self.config['registry_path']);st=p.stat();finger=(st.st_ino,st.st_mtime_ns,st.st_size)
            if finger!=self._registry_stat:
                new=Registry(str(p),production=self.config['production'])
                if new.revision<self.registry.revision or new.revision==self.registry.revision and (new.profiles!=self.registry.profiles or new.executions!=self.registry.executions):
                    raise Fault('PROFILE_MISMATCH','Invalid registry revision')
                self.registry=new;self._registry_stat=finger;self.registry_error=None
        except Exception:self.registry_error='REGISTRY_RELOAD_FAILED'
    def authorized(self,uid,profile=None,purpose=None,cls=None):
        self.refresh_registry()
        rule=self.config['identities'].get(str(uid))
        if not rule or profile is not None and profile not in rule['profiles'] or purpose is not None and purpose not in rule['purposes'] or cls is not None and cls not in rule['classes']:
            raise Fault('UNAUTHORIZED','Caller policy denies this request')
        if profile is not None:return self.registry.get(profile)
        return rule
    def release(self,conn,token):
        lease=conn.leases.pop(token,None)
        if lease:lease.session.lease_count=max(0,lease.session.lease_count-1);lease.session.last_used=time.monotonic()
    def lease(self,conn,token,profile=None):
        lease=conn.leases.get(token)
        if not lease:raise Fault('LEASE_EXPIRED','Lease missing or belongs to another connection')
        if time.monotonic()>lease.expiry:
            self.release(conn,token);raise Fault('LEASE_EXPIRED','Lease expired')
        if profile and profile!=lease.session.profile:raise Fault('PROFILE_MISMATCH','Lease profile mismatch')
        self.authorized(conn.uid,lease.session.profile)
        if getattr(lease.session,'entry',None):self.registry.execution(lease.session.profile,lease.session.entry['certificate']['execution_id'])
        if lease.session.state!='READY':raise Fault('BACKEND_UNAVAILABLE','Lease worker unavailable; reacquire',True)
        return lease
    def execution_valid(self,worker):
        try:
            if not getattr(worker,'entry',None):return self.registry.get(worker.profile)
            current=self.registry.execution(worker.profile,worker.entry['certificate']['execution_id'])
            if current!=worker.entry:return None
            return current
        except Exception:return None
    def is_pinned(self,worker):
        if worker.profile not in self.config['warm_profiles']:return False
        return next((w for w in self.sessions.values() if w.profile==worker.profile and w.state in ('READY','LOADING')),None) is worker

    def evictable(self, worker):
        return (worker.state == 'READY' and not worker.lease_count and not worker.running
                and not self.is_pinned(worker) and not worker.reclamation_pending
                and not getattr(worker, 'device_reclamation_pending', False))

    def worker_memory_room(self):
        from .capacity import limits
        ceiling, headroom, _ = limits(self)
        return ceiling - headroom

    def placement(self,profile,hint='auto',workload='interactive',constraints=None):
        candidates=self.registry.candidates(profile)
        from .hardware import placement_constraints
        constraints=constraints or {}
        hint,kind,graph=placement_constraints(hint,constraints.get('device_kind'),constraints.get('cpu_graph_fallback'))
        sessions={};reservations=collections.Counter()
        for reservation in getattr(self,'preparation_device_reservations',{}).values():
            reservations[reservation['device']]+=reservation['bytes']
        native=[w for w in getattr(self,'native_sessions',{}).values() if w.state in ('READY','LOADING') or w.reclamation_pending or w.device_reclamation_pending]
        for worker in native:
            reservations[worker.entry['execution']['device']['id']]+=worker.variant['device_memory_bytes']
        for w in self.sessions.values():
            if not getattr(w,'entry',None):continue
            entry=w.entry;eid=entry['certificate']['execution_id']
            if (w.state=='FAILED' and time.monotonic()-w.last_used<self.config['limits']['worker_cooldown_seconds']) or getattr(w,'device_reclamation_pending',False):
                candidates=[e for e in candidates if e['certificate']['execution_id']!=eid]
            if w.state in ('READY','LOADING') or w.reclamation_pending or getattr(w,'device_reclamation_pending',False):
                device=entry['execution']['device'].get('id','cpu')
                reservations[device]+=entry.get('device_memory_bytes',0)
                per_batch=entry.get('performance',{}).get(workload+'_p95_ms',0)
                queue=sum(len(q) for q in w.queues.values())+bool(w.running)
                sessions[eid]={'ready':w.state=='READY','reserved':True,'queued_ms':queue*per_batch}
        from . import capacity
        cold_errors = []
        available = []
        memory = capacity.system_memory()
        fixed = [w for w in capacity.all_workers(self)
                 if w.state in ('READY', 'LOADING') and not capacity.idle(self, w)]
        fixed_ram = sum(w.entry['load_memory_bytes'] for w in fixed)
        temporary = []
        for entry in candidates:
            load = capacity.Load.from_entry(entry)
            if load.execution in sessions:
                available.append(entry)
                continue
            row = capacity.estimate(self, load, self.devices, memory)
            if row['state'] == 'exceeds_limits':
                cold_errors.append(row['message'])
            elif len(fixed) >= self.config['limits']['max_sessions']:
                temporary.append("InferenceD model slots are occupied. Wait for active requests or review max_sessions.")
            elif fixed_ram + load.ram + row['ram_headroom_bytes'] > row['ram_limit_bytes']:
                needed = capacity.size(fixed_ram + load.ram + row['ram_headroom_bytes'])
                cap = capacity.size(row['ram_limit_bytes'])
                temporary.append(f"Active reservations, this load and headroom require {needed}. The ceiling is {cap}. Wait for active work or increase memory_bytes and MemoryMax if RAM permits.")
            else:
                available.append(entry)
        if temporary and not available:
            raise Fault('RESOURCE_EXHAUSTED', temporary[0], True)
        if cold_errors and not available:
            raise Fault('RESOURCE_EXHAUSTED', cold_errors[0], False)
        candidates = available
        measured=[self.measurements.estimate(e) for e in candidates if 'performance' in e]
        if not measured and len(candidates)==1 and candidates[0]['execution']['provider']=='CPUExecutionProvider' and hint!='accelerator_required' and not kind:
            return candidates[0],{'placement':'cpu','fallback':hint=='accelerator_preferred','policy':'balanced','basis':'legacy_single_certified_execution'}
        def rank(devices, reserved):
            return choose(measured, devices, placement=hint, device_kind=kind, workload=workload,
                          sessions=sessions, budgets=self.config.get('device_budgets', {}), reservations=reserved,
                          reserve_bytes=self.config['limits'].get('device_memory_reserve', 512*MiB),
                          graph_fallback=graph, workload_hint=constraints.get('workload'))
        try:
            selected, reason = rank(self.devices, reservations)
        except Fault as error:
            if error.code != 'RESOURCE_EXHAUSTED':
                raise
            # Plan against the space that idle workers on this device can return.
            # Admission checks the real counters again after each eviction.
            reclaimable = collections.Counter()
            for worker in capacity.all_workers(self):
                if capacity.idle(self, worker):
                    reclaimable[capacity.worker_device(worker)] += getattr(worker, 'variant', worker.entry).get('device_memory_bytes', 0)
            planned = [dataclasses.replace(d, memory_free=d.memory_free + reclaimable[d.id])
                       if d.memory_free is not None else d for d in self.devices]
            try:
                selected, reason = rank(planned, reservations - reclaimable)
            except Fault:
                raise Fault('RESOURCE_EXHAUSTED', 'GPU reservations or free VRAM cannot accommodate this execution. Wait for active GPU work or inspect the model and device budget.', True) from error
        # Cost observations cannot modify the authoritative registry entry.
        return self.registry.execution(profile,selected['certificate']['execution_id']),reason
    async def get_worker(self,profile,placement='auto',workload='interactive',constraints=None):
        async with self.lock:
            entry,reason=self.placement(profile,placement,workload,constraints)
            SELECTION.set(reason)
            eid=entry['certificate']['execution_id']
            # Keep legacy primary keys for compatible lifecycle/status callers;
            # every alternate is keyed by its complete execution identity.
            key=profile if eid==self.registry.get(profile)['certificate']['execution_id'] else eid
            old=self.sessions.get(key)
            if old and old.state=='READY':
                if self.execution_valid(old):old.selection=reason;return old
                await old.kill()
            if old and old.state=='FAILED' and time.monotonic()-old.last_used<self.config['limits']['worker_cooldown_seconds']:raise Fault('BACKEND_UNAVAILABLE','Worker restart cooldown',True)
            if old and (old.reclamation_pending or getattr(old,'device_reclamation_pending',False)):raise Fault('RESOURCE_EXHAUSTED','Previous worker resources are still being reclaimed',True)
            if key in self.loading:task=self.loading[key]
            else:
                from .capacity import Load, make_room
                await make_room(self, Load.from_entry(entry))
                worker=Worker(self,profile);worker.entry=entry;worker.selection=reason;self.sessions[key]=worker
                task=asyncio.create_task(worker.start());self.loading[key]=task
                task.add_done_callback(lambda t,k=key:self.loading.pop(k,None))
                task.add_done_callback(lambda t:t.exception() if not t.cancelled() else None)
        return await asyncio.shield(task)
    def dequeue(self,job):
        self.queue_count-=1;self.queue_bytes-=job.size;self.queued_by_uid[job.uid]-=1
    async def embed(self,conn,p,deadline):
        lease=self.lease(conn,p['lease'],p['profile_id']);purpose=p.get('purpose','run');entry=self.authorized(conn.uid,p['profile_id'],purpose,lease.service_class)
        generic='tensors' in p
        if generic != (entry['contract']['task']=='onnx_tensor'):raise Fault('PROFILE_MISMATCH','Method does not match registered task')
        if generic:
            from .tensors import validate_tensors
            validate_tensors(p['tensors'],entry['contract']['inputs'])
        limit=self.config['limits'];size=len(encode(p)) if generic else sum(len(x.encode('utf-8')) for x in p['texts'])
        if self.queue_count>=limit['queue_total'] or self.queue_bytes+size>limit['queue_bytes'] or self.queued_by_uid[conn.uid]>=limit['requests_per_uid']:raise Fault('QUEUE_FULL','Inference queue is full',True)
        loop=asyncio.get_running_loop();job=Job(conn.uid,secrets.token_hex(12),p.get('texts',[]),purpose,lease.service_class,deadline,loop.create_future(),asyncio.Event(),size,time.monotonic())
        job.tensors=p.get('tensors')
        self.queue_count+=1;self.queue_bytes+=size;self.queued_by_uid[conn.uid]+=1
        lease.session.queues[lease.service_class].append(job);lease.session.event.set()
        try:
            result=await asyncio.shield(job.future)
            self.lease(conn,p['lease'],p['profile_id']);self.authorized(conn.uid,p['profile_id'],purpose)
            return result
        finally:
            if not job.future.done():
                job.cancelled.set();job.future.cancel()
                for q in lease.session.queues.values():
                    try:q.remove(job)
                    except ValueError:continue
                    self.dequeue(job);break
    async def dispatch(self,conn,req,deadline):
        method,p=req['method'],req['params'];rule=self.authorized(conn.uid)
        if method=='hello':return {'version':1,'server_instance_id':self.instance,'limits':{'request_bytes':262144,'response_bytes':4194304,'query_batch':8,'document_batch':32},'capabilities':['onnx_tensor','readable_names','device_constraints','text_embedding','cpu','hardware_broker','measured_auto','leases','cancel']}
        if method=='list_profiles':
            entries=[self.registry.describe(v) for v in rule['profiles'] if v in self.registry.profiles and self.registry.profiles[v]['state']=='APPROVED'];off=p.get('offset',0);lim=p.get('limit',100)
            return {'profiles':entries[off:off+lim],'next_offset':off+lim if off+lim<len(entries) else None}
        if method=='resolve_profile':
            profile=self.registry.names.get(p['name'])
            if profile not in rule['profiles']:raise Fault('PROFILE_NOT_FOUND','Model name is not available to this caller')
            self.authorized(conn.uid,profile)
            return {'profile_id':profile,'model_name':p['name'],'registry_revision':self.registry.revision}
        if method=='describe_profile':
            self.authorized(conn.uid,p['profile_id']);d=self.registry.describe(p['profile_id']);states=[w.state for w in self.sessions.values() if w.profile==p['profile_id']];d['readiness']='READY' if 'READY' in states else (states[0] if states else 'UNLOADED');return d
        if method=='acquire':
            profile=p['profile_id'];cls=p.get('service_class','interactive');self.authorized(conn.uid,profile,cls=cls)
            if len(conn.leases)>=8:raise Fault('RESOURCE_EXHAUSTED','Lease limit reached')
            w=await self.get_worker(profile,p.get('placement','auto'),cls,p);self.authorized(conn.uid,profile,cls=cls)
            if len(conn.leases)>=8:raise Fault('RESOURCE_EXHAUSTED','Lease limit reached')
            token=secrets.token_hex(24);duration=self.config['limits']['lease_seconds'];lease=Lease(token,conn,w,cls,time.monotonic()+duration);conn.leases[token]=lease;w.lease_count+=1
            return w.ready|{'lease':token,'expires_in_ms':duration*1000,'placement':w.entry['execution']['device']['type'],'fallback':p.get('placement')=='accelerator_preferred' and w.entry['execution']['device']['type']=='cpu','selection':SELECTION.get() or w.selection}
        if method in ('embed','run'):return await self.embed(conn,p,deadline)
        if method=='release':self.release(conn,p['lease']);return {'released':True}
        if method=='renew':
            lease=self.lease(conn,p['lease']);duration=self.config['limits']['lease_seconds'];lease.expiry=time.monotonic()+duration;return {'expires_in_ms':duration*1000}
        if method=='get_status':
            if 'lease' in p:
                lease=self.lease(conn,p['lease']);return {'state':lease.session.state,'profile_id':lease.session.profile,'expires_in_ms':max(0,int((lease.expiry-time.monotonic())*1000))}
            if 'request_id' in p:return {'state':'pending' if p['request_id'] in conn.tasks else 'terminal_or_unknown'}
            return {'state':'ready','containment':self.resources.status(),'logging_degraded':self.logging_degraded,'measurement_cache_degraded':self.measurements.degraded,'metrics':self.own_metrics(conn.uid),'registry_error':self.registry_error,'background_paused':self.background_paused,'load_sensor_available':self.load_sensor_available,'hardware':[dataclasses.asdict(d) for d in self.devices],'profiles':[{'profile_id':w.profile,'execution_id':w.entry['certificate']['execution_id'] if getattr(w,'entry',None) else None,'placement':w.entry['execution']['device']['type'] if getattr(w,'entry',None) else 'cpu','state':w.state,'resident':w.state=='READY','memory':w.usage,'memory_peak_bytes':w.memory_peak,'reclamation_pending':w.reclamation_pending,'device_reclamation_pending':getattr(w,'device_reclamation_pending',False),'device_memory_current_bytes':getattr(w,'device_memory_current',None),'device_memory_peak_bytes':getattr(w,'device_memory_peak',0)} for k,w in self.sessions.items() if w.profile in rule['profiles']],'own_leases':len(conn.leases),'own_outstanding':self.request_counts[conn.uid]}
        raise Fault('PROTOCOL_ERROR','Unknown method')
    async def accept(self,reader,writer):
        if self.closed:
            writer.transport.abort();return
        sock=writer.get_extra_info('socket');_,uid,_=struct.unpack('3i',sock.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,12))
        counts=sum(c.uid==uid for c in self.connections);limits=self.config['limits']
        if str(uid) not in self.config['identities'] or len(self.connections)>=limits['max_connections'] or counts>=limits['connections_per_uid']:
            writer.close();await writer.wait_closed();return
        conn=Connection(self,reader,writer,uid);self.connections.add(conn);task=asyncio.current_task();self.connection_tasks.add(task)
        try:await conn.run()
        finally:self.connection_tasks.discard(task)
    async def maintain(self):
        while not self.closed:
            await asyncio.sleep(.5);now=time.monotonic()
            # Registry publication is immutable/atomic; invalid replacement retains
            # the last valid snapshot and exposes an error instead of broadening access.
            self.refresh_registry()
            if now-self.last_device_probe>3:
                self.devices,allocations=await asyncio.gather(asyncio.to_thread(discover),asyncio.to_thread(process_memory))
                from .capacity import relieve_pressure
                await relieve_pressure(self)
                self.last_device_probe=now
                for worker in self.sessions.values():
                    if not getattr(worker,'entry',None) or worker.entry['execution']['provider']!='CUDAExecutionProvider':continue
                    if worker.proc:worker.device_pids |= descendant_pids(worker.proc.pid)
                    if allocations is None:
                        worker.device_memory_current=None;continue
                    device=worker.entry['execution']['device']['id']
                    worker.device_memory_current=sum(allocations.get(pid,{}).get(device,0) for pid in worker.device_pids)
                    worker.device_memory_peak=max(worker.device_memory_peak,worker.device_memory_current)
                    if worker.device_memory_current>worker.entry['device_memory_bytes']:await worker.kill()
                    if worker.device_reclamation_pending and worker.proc and worker.proc.returncode is not None and not any(pid in allocations for pid in worker.device_pids):
                        worker.device_reclamation_pending=False
            for k,w in list(self.sessions.items()):
                if not self.execution_valid(w):await w.kill()
            for conn in list(self.connections):
                for token,lease in list(conn.leases.items()):
                    if now>lease.expiry or lease.session.state=='FAILED':self.release(conn,token)
            for k,w in list(self.sessions.items()):
                if w.resource and not w.resource.removed:
                    try:
                        w.usage=self.resources.usage(w.resource)
                        if not self.resources.contained and w.proc:
                            w.usage['memory_current_bytes']=descendant_rss(w.proc.pid);w.usage['accounting']='development_rss_watchdog'
                        current=w.usage.get('memory_current_bytes') or 0;w.memory_peak=max(w.memory_peak,current,w.usage.get('memory_peak_bytes') or 0)
                        if current>w.resource.memory_bytes:await w.kill()
                        if w.reclamation_pending and not w.usage.get('populated'):
                            self.resources.remove(w.resource);w.reclamation_pending=False
                    except Exception:w.reclamation_pending=True
                if w.proc and w.proc.returncode is not None and w.state=='READY':await w.kill()
                if w.state=='READY' and not w.lease_count and not w.running and not self.is_pinned(w) and now-w.last_used>self.config['limits']['idle_seconds']:await w.kill(graceful=True)
            if now-self.last_measurement_save>30:
                self.measurements.save();self.last_measurement_save=now
            if now-self.last_log_prune>3600:
                self.last_log_prune=now
                try:
                    for p in pathlib.Path(self.config['state_dir']).glob('events.log.*'):
                        if p.is_file() and not p.is_symlink() and time.time()-p.stat().st_mtime>14*86400:p.unlink()
                except OSError:self.logging_degraded=True
            try:
                info=dict(line.split(':',1) for line in pathlib.Path('/proc/meminfo').read_text().splitlines())
                memory=int(info['MemAvailable'].strip().split()[0])*1024
                pressure=float(pathlib.Path('/proc/pressure/cpu').read_text().split('avg10=')[1].split()[0])
                reserve=self.config['limits']['background_memory_reserve'];threshold=self.config['limits']['background_cpu_pressure']
                self.load_sensor_available=True
                if self.background_paused:
                    if memory>reserve*1.25 and pressure<threshold*.7:self.background_paused=False
                else:self.background_paused=memory<reserve or pressure>threshold
            except (OSError,ValueError,KeyError,IndexError):self.load_sensor_available=False
    async def start(self):
        self.resources.prepare()
        self.devices=await asyncio.to_thread(discover);self.last_device_probe=time.monotonic()
        path=pathlib.Path(self.config['socket_path']);path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists() or path.is_symlink():
            s=path.lstat()
            if not stat.S_ISSOCK(s.st_mode) or s.st_uid!=os.geteuid():raise Fault('UNAUTHORIZED','Unsafe existing socket path')
            probe=socket.socket(socket.AF_UNIX)
            try:
                probe.connect(str(path));raise Fault('RESOURCE_EXHAUSTED','Another daemon is active')
            except ConnectionRefusedError:path.unlink()
            finally:probe.close()
        self.server=await asyncio.start_unix_server(self.accept,str(path),limit=262148);os.chmod(path,0o660)
        self.maintenance=asyncio.create_task(self.maintain());self.log.info('supervisor_started instance=%s',self.instance)
        for profile in self.config['warm_profiles']:
            task=asyncio.create_task(self.get_worker(profile));task.add_done_callback(lambda t:t.exception() if not t.cancelled() else None)
        return self
    async def close(self):
        self.closed=True
        if self.server:self.server.close()
        if self.maintenance:self.maintenance.cancel();await asyncio.gather(self.maintenance,return_exceptions=True)
        for conn in list(self.connections):conn.writer.transport.abort()
        for task in list(self.connection_tasks):task.cancel()
        await asyncio.gather(*list(self.connection_tasks),return_exceptions=True)
        if self.server:await self.server.wait_closed()
        for task in list(self.loading.values()):task.cancel()
        await asyncio.gather(*list(self.loading.values()),return_exceptions=True)
        for worker in self.sessions.values():await worker.kill()
        with contextlib.suppress(FileNotFoundError):pathlib.Path(self.config['socket_path']).unlink()
        self.measurements.save()
        for handler in self.log.handlers:handler.close()

async def serve(config):
    server=await Supervisor(config).start();stop=asyncio.Event();loop=asyncio.get_running_loop()
    for sig in (signal.SIGTERM,signal.SIGINT):loop.add_signal_handler(sig,stop.set)
    try:await stop.wait()
    finally:await server.close()

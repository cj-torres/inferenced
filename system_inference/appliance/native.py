"""Shared, isolated natural-input sessions under the existing resource broker."""
from __future__ import annotations
import asyncio
import base64
import contextlib
import os
from pathlib import Path
import secrets
import sys
import time
from types import SimpleNamespace
from ..server import Worker
from ..protocol import Fault,encode,receive
from ..worker_launch import PACKAGE_ROOT, code_mount, module_command
from ..hardware import discover
from ..backends import backend_for
from .catalogue import atomic_json
from .recipe_runtime import RecipeRuntimes
from .validation import parts

MiB=1024**2


class NativeWorker(Worker):
    def __init__(self,pool,model,variant,runtime):
        super().__init__(pool.api.broker,model['model_id'])
        self.pool,self.model,self.variant=pool,model,variant
        self.runtime=runtime
        self.entry={'execution':variant['execution'],'load_memory_bytes':variant['memory_bytes']}
        from .fair_queue import FairQueue
        self.serial=FairQueue(lambda:self.server.background_paused)

    async def start(self):
        cfg=self.server.config
        runtime=self.runtime
        record=Path(self.pool.api.options['state_dir'])/'worker-records'/(secrets.token_hex(16)+'.json')
        atomic_json(record,{'model':self.model,'execution':self.variant['execution']})
        command=[cfg.get('sandbox_helper','/usr/bin/bwrap'),'--unshare-user','--unshare-pid','--unshare-net','--unshare-ipc','--unshare-uts','--die-with-parent','--new-session','--clearenv','--proc','/proc','--dev','/dev','--tmpfs','/tmp','--dir','/run']
        for path in dict.fromkeys(['/usr','/bin','/sbin','/lib','/lib64','/etc/ld.so.cache','/etc/alternatives',*runtime['roots'],self.model['artifact_path']]):
            if os.path.exists(path):command+=['--ro-bind',path,path]
        command += [*code_mount(), '--ro-bind',str(record),'/run/model.json','--ro-bind',str(PACKAGE_ROOT/'data/machine-id'),'/etc/machine-id','--chdir','/tmp']
        for key,value in {'PATH':'/usr/bin:/bin','HOME':'/tmp','USER':'inference','LOGNAME':'inference','XDG_CACHE_HOME':'/tmp/cache','TORCHINDUCTOR_CACHE_DIR':'/tmp/torchinductor','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','HF_HUB_DISABLE_TELEMETRY':'1','PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'2','SYSTEM_INFERENCE_ISOLATED_WORKER':'1','SYSTEM_INFERENCE_HOST_UID':str(os.getuid())}.items():
            command+=['--setenv',key,value]
        for mode,node in backend_for(self.entry['execution']).device_mounts(self.entry['execution']):
            command+=['--dev-bind' if mode=='device' else '--ro-bind',node,node]
        command += [*module_command(runtime['python'], 'system_inference.appliance.native_worker'), '--record', '/run/model.json']
        gate='import os,sys;gate=os.read(0,1);sys.exit(71) if gate!=b"1" else os.execv(sys.argv[1],sys.argv[1:])'
        self.resource=self.server.resources.reserve('natural-'+secrets.token_hex(16),self.variant['memory_bytes'],pids=96)
        try:
            self.proc=await asyncio.create_subprocess_exec(sys.executable,'-I','-c',gate,*command,stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.DEVNULL,start_new_session=True)
            self.server.resources.attach(self.resource,self.proc.pid)
            self.proc.stdin.write(b'1');await self.proc.stdin.drain()
            ready=await asyncio.wait_for(receive(self.proc.stdout,4194304),600)
            if ready.get('type')!='ready':
                error=ready.get('error',{});raise Fault(error.get('code','BACKEND_INCOMPATIBLE'),error.get('message','Natural-input worker could not load'))
            if ready.get('model_id')!=self.model['model_id'] or ready.get('execution_id')!=self.variant['execution']['execution_id']:
                raise Fault('PROFILE_MISMATCH','Worker loaded a different execution')
            self.ready=ready;self.state='READY'
            return self
        except BaseException:
            await self.kill();raise
        finally:record.unlink(missing_ok=True)

    async def execute(self,uid,value,job):
        # Normalizing a near-limit public request to its immutable ID can grow
        # the frame. Detect that before opening a request on a resident worker.
        request_frame = encode({'id': job.id, 'request': value}, 262144)
        self.lease_count+=1
        try:
            async with self.serial.slot(uid,value.get('schedule',{}).get('service_class','interactive')):
                if self.state!='READY':raise Fault('BACKEND_UNAVAILABLE','Worker is no longer ready')
                self.running=job
                input_parts = value['input'].values() if value['task'] == 'tensor' else parts(value)
                tokens = {part['blob_id'] for part in input_parts if 'blob_id' in part}
                blobs = {token: self.pool.api.inputs.owned(uid, token, committed=True, job_id=job.id) for token in tokens}
                async def send(message):
                    self.proc.stdin.write(encode(message,262144));await self.proc.stdin.drain()
                try:
                    await send({'id':job.id,'begin':{k:{'size':b.size,'sha256':b.sha256} for k,b in blobs.items()},'timeout_ms':max(1,int((job.deadline-time.monotonic())*1000))})
                    for token,blob in blobs.items():
                        with blob.path.open('rb') as stream:
                            offset=0
                            while data:=stream.read(131072):
                                await send({'id':job.id,'blob_id':token,'offset':offset,'data_base64':base64.b64encode(data).decode()})
                                offset+=len(data)
                    job.phase('RUNNING')
                    self.proc.stdin.write(request_frame)
                    await self.proc.stdin.drain()
                    reply=await receive(self.proc.stdout,4194304)
                    if reply.get('id')!=job.id:raise Fault('WORKER_FAILED','Worker correlation mismatch')
                    if not reply.get('ok'):
                        error=reply.get('error',{});raise Fault(error.get('code','WORKER_FAILED'),error.get('message','Natural input inference failed'))
                    self.pool.api.model(uid,self.model['model_id'])
                    result=reply['data'];receipt=result.get('receipt',{})
                    if receipt.get('model_id')!=self.model['model_id'] or receipt.get('execution_id')!=self.variant['execution']['execution_id']:
                        raise Fault('PROFILE_MISMATCH','Worker result belongs to another execution')
                    from .results import validate_worker_result
                    validate_worker_result(result,self.model,self.variant['execution']['execution_id'],value)
                    receipt['catalogue_generation']=self.pool.api.catalogue.generation
                    return result
                except asyncio.CancelledError:
                    # The cgroup contains this worker and its media decoders.
                    # A cancellation cannot leave a native run holding memory.
                    await self.kill()
                    raise
                except Fault as error:
                    if error.code in ('PROTOCOL_ERROR','PROFILE_MISMATCH','WORKER_FAILED'):await self.kill()
                    raise
                except (asyncio.IncompleteReadError,ConnectionError):
                    await self.kill();raise Fault('WORKER_FAILED','Natural-input worker exited') from None
                finally:self.running=None;self.last_used=time.monotonic()
        finally:self.lease_count=max(0,self.lease_count-1)


class NativePool:
    def __init__(self,api):
        self.api=api
        self.sessions={}
        self.runtimes=RecipeRuntimes(api.options)
        self.runtime={'python':sys.executable,'roots':[sys.prefix]}  # Metadata planning uses only the supervisor package.
        self.builds={}
        self.build_lock=asyncio.Lock()
        self.stage_devices={}
        self.api.broker.preparation_device_reservations=self.stage_devices
        self.api.broker.native_sessions=self.sessions

    async def runtime_build(self,recipe, selection=None):
        generation, runtime, _ = selection if selection is not None else self.runtimes.select(recipe)
        async with self.build_lock:
            old = self.builds.get(recipe)
            if old is None or old[0] != generation:
                from .stages import run
                folder=Path(self.api.options['state_dir']).resolve()/'runtime-probes'/secrets.token_hex(16)
                folder.mkdir(parents=True,exist_ok=True,mode=0o700)
                job=SimpleNamespace(state='CHECKING_RUNTIME',metadata={})
                try:
                    await asyncio.wait_for(run(self,job,'system_inference.appliance.v4.runtime_probe',['--recipe',recipe,'--output',folder/'result.json'],runtime=runtime,memory_bytes=512*1024**2,write_dirs=[folder]),600)
                    from .v4.common import read
                    self.builds[recipe]=(generation,read(folder/'result.json'))
                finally:
                    import shutil
                    shutil.rmtree(folder,ignore_errors=True)
            return self.builds[recipe][1]

    async def worker(self,model,schedule,*,workload=None,network=None):
        selection=self.runtimes.select(model['recipe'])
        build=await self.runtime_build(model['recipe'],selection)
        async with self.api.broker.lock:
            devices={d.id:d for d in discover() if d.accessible}
            requested=schedule.get('device','auto')
            candidates=[]
            for variant in model.get('variants',[]):
                from .placement_cost import inference_cost
                if network is not None:
                    from .graph_contracts import variant_contracts
                    if network not in variant_contracts(model, variant):
                        continue
                predicted=inference_cost(model,variant,workload)
                execution=variant['execution'];device=devices.get(execution['device']['id'])
                if execution['implementation']!=build:continue
                if not variant.get('certified') or not device or requested not in ('auto',device.kind):continue
                if schedule.get('cpu_graph_fallback')=='deny' and variant.get('cpu_graph_nodes',0):continue
                existing=self.sessions.get(execution['execution_id'])
                if existing and (existing.reclamation_pending or existing.device_reclamation_pending):continue
                if existing and existing.state=='READY':
                    candidates.append((predicted*(1+existing.lease_count),variant,existing));continue
                if device.kind!='cpu':
                    if device.memory_free is None or device.memory_free < variant['device_memory_bytes']+512*MiB:continue
                    budget=self.api.broker.config.get('device_budgets',{}).get(device.id,0)
                    reserved=sum(w.variant['device_memory_bytes'] for w in self.sessions.values() if (w.state in ('READY','LOADING') or w.device_reclamation_pending) and w.entry['execution']['device']['id']==device.id)
                    reserved+=sum(w.entry.get('device_memory_bytes',0) for w in self.api.broker.sessions.values() if (w.state in ('READY','LOADING') or w.device_reclamation_pending) and w.entry['execution']['device'].get('id')==device.id)
                    reserved+=sum(v['bytes'] for v in self.stage_devices.values() if v['device']==device.id)
                    if reserved+variant['device_memory_bytes']>budget:continue
                cost=variant['performance']['load_ms']/schedule.get('expected_runs',1)+predicted
                candidates.append((cost,variant,None))
            if not candidates:
                relevant=[v for v in model.get('variants',[]) if requested in ('auto',v['execution']['device']['type'])]
                if relevant and all(v['execution']['implementation']!=build for v in relevant):raise Fault('REVALIDATION_REQUIRED','Relevant serving components changed; revalidate this execution')
                raise Fault('BACKEND_UNAVAILABLE','No certified execution fits the requested hardware and current capacity')
            _,variant,existing=min(candidates,key=lambda v:v[0])
            if existing:return existing
            required=variant['memory_bytes'];broker=self.api.broker
            limits=broker.config['limits']
            room = broker.worker_memory_room()
            if required > room:
                raise Fault('RESOURCE_EXHAUSTED','Model exceeds the worker memory budget')
            while True:
                workers=[*self.sessions.values(),*broker.sessions.values()]
                active=sum(w.state in ('READY','LOADING') for w in workers)
                reserved=sum(h.memory_bytes for h in broker.resources.handles.values() if not h.removed)
                if active < limits['max_sessions'] and reserved+required <= room:
                    break
                idle=[w for w in workers if broker.evictable(w)]
                if not idle:raise Fault('RESOURCE_EXHAUSTED','All model capacity is reserved',True)
                await min(idle,key=lambda w:w.last_used).kill(graceful=True)
            worker=NativeWorker(self,model,variant,selection[1])
            self.sessions[variant['execution']['execution_id']]=worker
            # Load while holding the shared admission lock; no other worker can
            # race the memory or device reservation.
            return await worker.start()

    async def infer(self,uid,model,value,job):
        from .preflight import inspect
        network = value.get('network') if value['task'] == 'tensor' else None
        workload = None if network is not None else await inspect(self, uid, value, job, self.runtimes.select(model['recipe'])[1])
        if workload is not None:
            job.metadata['workload'] = workload
        job.phase('PLACING')
        if value.get('pin_id'):
            pin=self.api.pin_owned(uid,value['pin_id'])
            if pin.model_id!=model['model_id'] or pin.receipt.get('package_id')!=model.get('package_id'):raise Fault('PIN_CONFLICT','Pin belongs to another immutable model package')
            worker=pin.conn.leases[pin.lease].session
            device=value.get('schedule',{}).get('device','auto')
            if device not in ('auto',worker.entry['execution']['device']['type']):raise Fault('PIN_CONFLICT','Pin conflicts with requested hardware')
            if value.get('schedule',{}).get('cpu_graph_fallback')=='deny' and worker.variant.get('cpu_graph_nodes',0):raise Fault('PIN_CONFLICT','Pin permits CPU graph fallback')
            if network is not None:
                from .graph_contracts import variant_contracts
                if network not in variant_contracts(model, worker.variant):
                    raise Fault('PIN_CONFLICT', 'Pinned execution has no certificate for this tensor graph')
        else:
            worker = await self.worker(model, value.get('schedule', {}), workload=workload, network=network)
        result=await worker.execute(uid,value,job)
        result['receipt'].update(package_id=model.get('package_id'),artifact_id=model['artifact_id'])
        if network is not None:
            result['receipt']['selection'] = {'device_request': value.get('schedule', {}).get('device', 'auto'), 'network': network}
            return result
        from .placement_cost import inference_cost
        result['receipt']['selection']={'device_request':value.get('schedule',{}).get('device','auto'),'estimated_pipeline_ms':inference_cost(model,worker.variant,workload),'workload':workload,'cost_method':'bounded_reference_scaling_v1','cold_load_ms':worker.variant['performance']['load_ms'],'measurement_cache_state':worker.variant['performance'].get('cache_state','unspecified')}
        return result

    async def pin(self,uid,model,params,job):
        from .service import Pin
        worker=await self.worker(model,params.get('schedule',{}))
        if sum(p.uid==uid for p in self.api.pins.values())>=2:raise Fault('RESOURCE_EXHAUSTED','Pin quota exceeded')
        token='l_'+secrets.token_urlsafe(24)
        conn=SimpleNamespace(uid=uid,leases={token:SimpleNamespace(session=worker,expiry=time.monotonic()+params['ttl_seconds'])})
        worker.lease_count+=1
        receipt={'lease':token,'package_id':model.get('package_id'),'execution_id':worker.ready['execution_id'],'placement':worker.entry['execution']['device']['type']}
        pin=Pin('p_'+secrets.token_urlsafe(24),uid,model['model_id'],conn,token,receipt,time.monotonic()+params['ttl_seconds'])
        self.api.pins[pin.id]=pin
        return {'pin_id':pin.id,'model_id':model['model_id'],'package_id':model.get('package_id'),'execution_id':receipt['execution_id'],'placement':receipt['placement'],'expires_in_seconds':params['ttl_seconds'],'state':'READY'}

    async def close(self):
        await asyncio.gather(*(w.kill(graceful=True) for w in self.sessions.values()),return_exceptions=True)

    async def maintain(self):
        from ..hardware import process_memory
        from ..server import descendant_pids
        allocations=await asyncio.to_thread(process_memory)
        if allocations is not None:
            for key,value in list(self.stage_devices.items()):
                if value.get('pending') and not any(pid in allocations for pid in value['pids']):self.stage_devices.pop(key,None)
        for worker in list(self.sessions.values()):
            worker.serial.wake()
            if worker.proc and worker.state=='READY' and worker.proc.returncode is not None:
                await worker.kill()
            if worker.resource and not worker.resource.removed:
                worker.usage=self.api.broker.resources.usage(worker.resource)
                worker.memory_peak=max(worker.memory_peak,worker.usage.get('memory_peak_bytes') or 0)
            if worker.entry['execution']['device']['type']=='gpu':
                if worker.proc and worker.proc.returncode is None:worker.device_pids|=descendant_pids(worker.proc.pid)
                if allocations is not None:
                    device=worker.entry['execution']['device']['id']
                    worker.device_memory_current=sum(allocations.get(pid,{}).get(device,0) for pid in worker.device_pids)
                    worker.device_memory_peak=max(worker.device_memory_peak,worker.device_memory_current)
                    if worker.device_memory_current>worker.variant['device_memory_bytes']:await worker.kill()
                    if worker.device_reclamation_pending and worker.proc.returncode is not None and not any(pid in allocations for pid in worker.device_pids):worker.device_reclamation_pending=False
            if worker.state=='READY' and not worker.lease_count and not worker.running and time.monotonic()-worker.last_used>self.api.broker.config['limits']['idle_seconds']:
                await worker.kill(graceful=True)

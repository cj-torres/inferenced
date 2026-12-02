"""Protocol-2 natural-input API layered over the isolated shared broker."""
from __future__ import annotations
import asyncio
import contextlib
from dataclasses import dataclass
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import struct
import time
from types import SimpleNamespace
from ..config import load_config
from ..protocol import Fault, exact, integer, receive, encode, validate_request
from ..server import Supervisor,Connection,convert_error
from .catalogue import Catalogue,legacy_catalogue
from .inputs import Inputs
from .jobs import Jobs,Deduplication,TERMINAL
from .validation import request as validate_natural,parts,validate,tensor_input


@dataclass
class Pin:
    id: str
    uid: int
    model_id: str
    conn: object
    lease: str
    receipt: dict
    expires: float


class PackageAPI:
    def __init__(self, broker, options):
        self.broker,self.options = broker,options
        state = Path(options['state_dir'])
        state.mkdir(parents=True,exist_ok=True,mode=0o700)
        if state.is_symlink() or state.stat().st_uid!=os.geteuid():raise Fault('UNAUTHORIZED','Package state must be owned by the service identity')
        os.chmod(state,0o700)
        import fcntl
        self.state_lock=os.open(state/'instance.lock',os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
        try:fcntl.flock(self.state_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            os.close(self.state_lock)
            raise Fault('RESOURCE_EXHAUSTED','Package state is already in use') from None
        from .v4.packages import CompactCatalogue
        self.catalogue = CompactCatalogue(state,legacy=legacy_catalogue(broker.registry,broker.config['identities']))
        self.inputs = Inputs(state/'inputs')
        self.jobs,self.dedup = Jobs(),Deduplication()
        self.pins = {}
        from .native import NativePool
        self.native = NativePool(self)
        from .v4.control import Control
        self.package_control=Control(self)
        self.registrations=self.package_control.jobs

    def model(self, uid, reference):
        return self.catalogue.resolve(uid,reference)

    async def acquire_legacy(self, uid, model, schedule, deadline):
        conn = SimpleNamespace(uid=uid,leases={})
        params = {'profile_id':model['legacy_profile_id'],'placement':'auto','service_class':schedule.get('service_class','interactive')}
        if schedule.get('device','auto') != 'auto':params['device_kind']=schedule['device']
        if 'cpu_graph_fallback' in schedule:params['cpu_graph_fallback']=schedule['cpu_graph_fallback']
        if 'expected_runs' in schedule:params['workload']={'expected_runs':schedule['expected_runs']}
        receipt = await self.broker.dispatch(conn,{'method':'acquire','params':params},deadline)
        return conn,receipt

    async def infer(self, uid, value, job, bound_model=None):
        # Recheck authorization, but retain the exact accepted package when a
        # name is subsequently rebound to another package of the same model.
        model = self.model(uid,value['model']) if bound_model is None else bound_model
        self.model(uid,model['model_id'])
        job.phase('PREPROCESSING')
        if value['task'] != model['task']:
            raise Fault('PROFILE_MISMATCH','Requested task does not match model package')
        if 'legacy_profile_id' not in model:
            if not self.native:raise Fault('NOT_CERTIFIED','Package execution is not available')
            return await self.native.infer(uid,model,value,job)
        if value['task'] != 'embedding' or any(p['type'] != 'text' for p in parts(value)):
            raise Fault('UNSUPPORTED_MODALITY','This legacy profile accepts only text embeddings')
        texts = []
        for item in value['input']['items']:
            if len(item['parts']) != 1:
                raise Fault('UNSUPPORTED_MODALITY','This text recipe expects one text part per item')
            texts.append(item['parts'][0]['text'])
        pin = self.pins.get(value.get('pin_id'))
        if value.get('pin_id'):
            if not pin or pin.uid != uid or pin.expires < time.monotonic():raise Fault('STALE_HANDLE','Residency pin unavailable')
            if pin.model_id != model['model_id']:raise Fault('PIN_CONFLICT','Pin belongs to another immutable model')
            device = value.get('schedule',{}).get('device','auto')
            if device != 'auto' and device != pin.receipt['placement']:raise Fault('PIN_CONFLICT','Pin conflicts with required hardware')
            import copy
            original = pin.conn.leases.get(pin.lease)
            if not original:raise Fault('STALE_HANDLE','Pin execution is no longer available')
            if value.get('schedule',{}).get('cpu_graph_fallback') == 'deny' and pin.receipt.get('effective_placement',{}).get('cpu_graph_nodes',0):
                raise Fault('PIN_CONFLICT','Pin permits CPU graph fallback')
            lease = copy.copy(original)
            lease.expiry = job.deadline
            token = 'request-'+secrets.token_urlsafe(24)
            conn = SimpleNamespace(uid=uid,leases={token:lease})
            original.session.lease_count += 1
            receipt = pin.receipt | {'lease':token}
        else:
            conn,receipt = await self.acquire_legacy(uid,model,value.get('schedule',{}),job.deadline)
        try:
            job.phase('RUNNING')
            result = await self.broker.embed(conn,{'lease':receipt['lease'],'profile_id':model['legacy_profile_id'],
                'purpose':value.get('options',{}).get('purpose','query'),'texts':texts},job.deadline)
            self.model(uid,model['model_id'])
            job.phase('POSTPROCESSING')
            return {'task':'embedding','vectors':result['vectors'],'dimension':result['dimension'],
                'receipt':{'model_id':model['model_id'],'vector_space_id':model['vector_space_id'],
                'execution_id':result['execution_id'],'catalogue_generation':self.catalogue.generation,
                'placement':receipt['placement'],'effective_placement':receipt.get('effective_placement'),
                'token_counts':result['token_counts'],'truncated_tokens':result['truncated_tokens'],
                'purpose':result['purpose'],'normalization':result['normalization'],'timings_ms':{k:result[k] for k in ('queue_ms','inference_ms','total_ms') if k in result}}}
        finally:
            self.broker.release(conn,receipt['lease'])

    def submit(self, uid, value):
        if not isinstance(value, dict) or not isinstance(value.get('model'), str):
            raise Fault('PROTOCOL_ERROR', 'A registered model reference is required')
        model = self.model(uid, value['model'])
        if tensor_input(value):
            return self.submit_tensor(uid, value, model)
        value = {'schema_version': 1, 'task': model['task'], **value}
        validate_natural(value)
        value=json.loads(json.dumps(value))
        value['schedule']={**self.catalogue.document.get('name_defaults',{}).get(value['model'],{}),**value.get('schedule',{})}
        rule=self.broker.config['identities'][str(uid)]
        if value.get('schedule',{}).get('service_class','interactive') not in rule['classes']:
            raise Fault('UNAUTHORIZED','Caller cannot use this service class')
        if value['task']=='embedding' and value.get('options',{}).get('purpose','query') not in rule['purposes']:
            raise Fault('UNAUTHORIZED','Caller cannot use this embedding purpose')
        from .validation import model_request
        model_request(value,model)
        tokens = [p['blob_id'] for p in parts(value) if 'blob_id' in p]
        blobs=[self.inputs.owned(uid,token,committed=True) for token in set(tokens)]
        if sum(blob.size for blob in blobs)>256*1024**2:raise Fault('INPUT_LIMIT','Request exceeds its encoded input budget')
        frozen = json.loads(json.dumps(value));frozen['model']=model['model_id']
        job = self.jobs.create(uid,'inference',value.get('timeout_ms',60000),lambda job:self.infer(uid,frozen,job,model),
            metadata={'model_id':model['model_id'],'package_id':model.get('package_id')},cleanup=self.inputs.finish_job)
        try:self.inputs.retain(uid,tokens,job.id)
        except Exception:
            self.jobs.cancel(uid,job.id)
            raise
        return job.public()

    def submit_tensor(self, uid, value, model=None):
        from jsonschema import Draft202012Validator
        from ..tensors import validate_tensors
        from .graph_contracts import model_contracts, validate_graph_inputs, validate_graph_blob_sizes
        from .validation import validator

        exact(value, ('schema_version', 'task', 'model', 'network', 'input', 'schedule', 'timeout_ms', 'pin_id'),
              ('model', 'input'))
        if not isinstance(value['model'], str) or not integer(value.get('schema_version', 1), 1, 1) or value.get('task', 'tensor') != 'tensor':
            raise Fault('PROTOCOL_ERROR', 'Invalid tensor request')
        model = self.model(uid, value['model']) if model is None else model
        rule = self.broker.config['identities'][str(uid)]
        if not isinstance(value.get('schedule', {}), dict):
            raise Fault('PROTOCOL_ERROR', 'Invalid tensor schedule')
        schedule = {**self.catalogue.document.get('name_defaults', {}).get(value['model'], {}), **value.get('schedule', {})}
        if not Draft202012Validator(validator('natural-request.schema.json').schema['properties']['schedule']).is_valid(schedule):
            raise Fault('PROTOCOL_ERROR', 'Invalid tensor schedule')
        if schedule.get('service_class', 'interactive') not in rule['classes'] or 'run' not in rule['purposes']:
            raise Fault('UNAUTHORIZED', 'Tensor execution not permitted')
        timeout = value.get('timeout_ms', 60000)
        if not integer(timeout, 1, 600000):
            raise Fault('PROTOCOL_ERROR', 'Invalid tensor timeout')
        if 'pin_id' in value and not isinstance(value['pin_id'], str):
            raise Fault('PROTOCOL_ERROR', 'Invalid pin identifier')

        legacy = 'legacy_profile_id' in model
        blobs = {}
        network = value.get('network')
        if legacy:
            if model['task'] != 'tensor':
                raise Fault('PROFILE_MISMATCH', 'This legacy profile has no public tensor contract')
            if 'network' in value or 'pin_id' in value:
                raise Fault('UNSUPPORTED_OPTION', 'Legacy tensor profiles accept the default graph and automatic residency')
            validate_tensors(value['input'], model['contract']['inputs'])
        else:
            contracts = model_contracts(model)
            if not contracts:
                raise Fault('NOT_CERTIFIED', 'No qualified graph fits the tensor transport. Inspect the model and revalidate older packages')
            if 'network' not in value:
                if len(model['networks']) != 1:
                    raise Fault('NEEDS_INPUT', 'Select a network from models.describe for this multi-graph model')
                network = next(iter(model['networks']))
            if not isinstance(network, str) or network not in contracts:
                raise Fault('PROFILE_MISMATCH', 'This network has no qualified tensor contract')
            validate_graph_inputs(value['input'], contracts[network])
            tokens = {tensor['blob_id'] for tensor in value['input'].values() if 'blob_id' in tensor}
            blobs = {token: self.inputs.owned(uid, token, committed=True).size for token in tokens}
            validate_graph_blob_sizes(value['input'], blobs)
        request = {**value, 'model': model['model_id'], 'schedule': schedule, 'task': 'tensor'}
        request = json.loads(json.dumps(request))
        if not legacy:
            request['network'] = network

        async def execute(job):
            self.model(uid, model['model_id'])
            if not legacy:
                if not self.native:
                    raise Fault('NOT_CERTIFIED', 'Package execution is unavailable')
                return await self.native.infer(uid, model, request, job)
            job.phase('PLACING')
            conn, receipt = await self.acquire_legacy(uid, model, schedule, job.deadline)
            try:
                job.phase('RUNNING')
                result = await self.broker.embed(conn, {'lease': receipt['lease'], 'profile_id': model['legacy_profile_id'],
                                                        'tensors': request['input']}, job.deadline)
                self.model(uid, model['model_id'])
                return {'task': 'tensor', 'outputs': result['outputs'],
                        'receipt': {'model_id': model['model_id'], 'execution_id': receipt['execution_id'],
                                    'placement': receipt['placement'], 'effective_placement': receipt.get('effective_placement'),
                                    'catalogue_generation': self.catalogue.generation}}
            finally:
                self.broker.release(conn, receipt['lease'])
        job = self.jobs.create(uid, 'inference', timeout, execute, cleanup=self.inputs.finish_job,
                               metadata={'model_id': model['model_id'], 'package_id': model.get('package_id')})
        if blobs:
            try:
                self.inputs.retain(uid, blobs, job.id)
            except Exception:
                self.jobs.cancel(uid, job.id)
                raise
        return job.public()

    def residency(self, uid, params):
        self.model(uid,params['model'])
        schedule={**self.catalogue.document.get('name_defaults',{}).get(params['model'],{}),**params.get('schedule',{})}
        from .validation import validator
        import jsonschema
        try:jsonschema.Draft202012Validator(validator('natural-request.schema.json').schema['properties']['schedule']).validate(schedule)
        except jsonschema.ValidationError:raise Fault('PROTOCOL_ERROR','Invalid residency schedule') from None
        if schedule.get('service_class','interactive') not in self.broker.config['identities'][str(uid)]['classes']:
            raise Fault('UNAUTHORIZED','Caller cannot use this service class')
        model = self.model(uid,params['model'])
        if sum(p.uid == uid for p in self.pins.values()) >= 2:
            raise Fault('RESOURCE_EXHAUSTED','Caller residency pin quota exceeded')
        params={**params,'schedule':schedule}
        async def load(job):
            if 'legacy_profile_id' not in model:
                if not self.native:raise Fault('NOT_CERTIFIED','Package execution unavailable')
                return await self.native.pin(uid,model,params,job)
            conn,receipt = await self.acquire_legacy(uid,model,params.get('schedule',{}),job.deadline)
            if sum(p.uid == uid for p in self.pins.values()) >= 2:
                self.broker.release(conn,receipt['lease'])
                raise Fault('RESOURCE_EXHAUSTED','Caller residency pin quota exceeded')
            pin = Pin('p_'+secrets.token_urlsafe(24),uid,model['model_id'],conn,receipt['lease'],receipt,time.monotonic()+params['ttl_seconds'])
            self.pins[pin.id] = pin
            return {'pin_id':pin.id,'model_id':pin.model_id,'execution_id':receipt['execution_id'],
                    'expires_in_seconds':params['ttl_seconds'],'placement':receipt['placement'],'state':'READY'}
        return self.jobs.create(uid,'load',600000,load,metadata={'model_id':model['model_id']}).public()

    def pin_owned(self,uid,token):
        pin = self.pins.get(token)
        if not pin or pin.uid != uid or pin.expires < time.monotonic():raise Fault('STALE_HANDLE','Residency pin unavailable')
        return pin

    def release_pin(self,uid,token):
        pin = self.pin_owned(uid,token)
        self.broker.release(pin.conn,pin.lease)
        self.pins.pop(token)
        return {'released':True,'pin_id':token,'worker_may_remain_shared':True}

    async def dispatch(self,uid,method,p,*,control=False):
        if control:
            return await self.control(uid,method,p)
        if method=='models.list':
            exact(p,('cursor','limit'))
            rows=self.catalogue.summaries(uid);offset=int(p.get('cursor') or 0);limit=p.get('limit',32)
            if not integer(offset,0,512) or not integer(limit,1,100):raise Fault('PROTOCOL_ERROR','Invalid model page')
            return {'models':rows[offset:offset+limit],'next_cursor':str(offset+limit) if offset+limit<len(rows) else None}
        if method=='models.describe':
            exact(p,('model','resolved'),('model',));model=self.model(uid,p['model'])
            from .description import describe
            result=describe(model,self.catalogue.document.get('name_defaults',{}).get(p['model'],{}),resolved=p.get('resolved',False))
            from ..capacity import model_report
            result['capacity'] = model_report(self.broker, model)
            result['name_binding']=self.catalogue.snapshot['names'].get(p['model'])
            return result
        if method=='formats.list':
            exact(p,())
            return {'state':'DECODERS_IMPLEMENTED_CERTIFICATION_PENDING','text':['utf-8'],
                    'image':['jpeg','png','webp-still'],'audio':['wav-pcm','flac','mp3','ogg-vorbis','ogg-opus','m4a-aac'],
                    'video':['mp4-h264','mov-h264','webm-vp9']}
        if method=='input.begin':
            exact(p,('encoded_bytes','media_type_hint','idempotency_key'),('encoded_bytes','media_type_hint','idempotency_key'))
            return self.dedup.call(uid,method,p['idempotency_key'],p,lambda:self.inputs.begin(uid,p['encoded_bytes'],p['media_type_hint']))
        if method=='input.chunk':
            exact(p,('blob_id','offset','data_base64'),('blob_id','offset','data_base64'))
            return self.inputs.chunk(uid,p['blob_id'],p['offset'],p['data_base64'])
        if method=='input.commit':
            exact(p,('blob_id','encoded_bytes','sha256'),('blob_id','encoded_bytes'))
            return await asyncio.to_thread(self.inputs.commit,uid,p['blob_id'],p['encoded_bytes'],p.get('sha256'))
        if method in ('input.describe','input.release'):
            exact(p,('blob_id',),('blob_id',))
            return self.inputs.owned(uid,p['blob_id']).public() if method.endswith('describe') else self.inputs.release(uid,p['blob_id'])
        if method=='infer.submit':
            exact(p,('request','idempotency_key'),('request','idempotency_key'))
            return self.dedup.call(uid,method,p['idempotency_key'],p,lambda:self.submit(uid,p['request']))
        if method=='tensor.submit':
            exact(p,('request','idempotency_key'),('request','idempotency_key'))
            return self.dedup.call(uid,method,p['idempotency_key'],p,lambda:self.submit_tensor(uid,p['request']))
        if method=='residency.acquire':
            exact(p,('model','schedule','ttl_seconds','idempotency_key'),('model','ttl_seconds','idempotency_key'))
            if not integer(p['ttl_seconds'],60,86400):raise Fault('PROTOCOL_ERROR','Invalid residency TTL')
            return self.dedup.call(uid,method,p['idempotency_key'],p,lambda:self.residency(uid,p))
        if method=='residency.list':
            exact(p,('model',));identity=self.model(uid,p['model'])['model_id'] if p.get('model') else None
            result = {'pins':[{'pin_id':pin.id,'model_id':pin.model_id,'execution_id':pin.receipt['execution_id'],'placement':pin.receipt['placement'],
                'expires_in_seconds':max(0,int(pin.expires-time.monotonic()))} for pin in self.pins.values() if pin.uid==uid and (not identity or pin.model_id==identity)]}
            if identity is not None and self.native:
                result['workers'] = [
                    {'execution_id': execution_id, 'placement': worker.entry['execution']['device']['type'],
                     'state': worker.state, 'resident': worker.state == 'READY',
                     'reclamation_pending': worker.reclamation_pending,
                     'device_reclamation_pending': worker.device_reclamation_pending,
                     'device_memory_current_bytes': worker.device_memory_current}
                    for execution_id, worker in self.native.sessions.items() if worker.model['model_id'] == identity]
            return result
        if method in ('residency.renew','residency.release'):
            exact(p,('pin_id','ttl_seconds') if method.endswith('renew') else ('pin_id',),('pin_id',))
            pin=self.pin_owned(uid,p['pin_id'])
            if method.endswith('release'):return self.release_pin(uid,pin.id)
            if not integer(p.get('ttl_seconds'),60,86400):raise Fault('PROTOCOL_ERROR','Invalid residency TTL')
            pin.expires=time.monotonic()+p['ttl_seconds'];return {'pin_id':pin.id,'expires_in_seconds':p['ttl_seconds']}
        if method=='job.list':
            exact(p,());return {'jobs':[j.public() for j in self.jobs.records.values() if j.uid==uid]}
        if method.startswith('job.'):
            return await self.job_method(uid,method,p)
        if method=='status':
            exact(p,());return {'server_instance_id':self.broker.instance,'catalogue_generation':self.catalogue.generation,
             'catalogue_error':self.catalogue.error,'containment':self.broker.resources.status(),
             'models':self.catalogue.summaries(uid),'active_jobs':sum(j.uid==uid and j.state not in TERMINAL for j in self.jobs.records.values()),
             'preparation':self.package_control.status(uid)}
        raise Fault('PROTOCOL_ERROR','Unknown public method')

    async def job_method(self,uid,method,p,store=None):
        store = store or self.jobs
        exact(p,('job_id','after_revision','wait_ms') if method.endswith('wait') else ('job_id',),('job_id',))
        job=store.owned(uid,p['job_id'])
        if method=='job.get':return job.public()
        if method=='job.wait':
            if not integer(p.get('after_revision',0),0,2**53-1) or not integer(p.get('wait_ms',0),0,30000):raise Fault('PROTOCOL_ERROR','Invalid job wait')
            return await store.wait(uid,job.id,p.get('after_revision',0),p.get('wait_ms',0))
        if method=='job.cancel':return store.cancel(uid,job.id)
        if method=='job.release':return store.release(uid,job.id)
        if method=='job.result':
            if job.state not in TERMINAL:return job.public()
            if job.error:
                error=Fault(job.error['code'],job.error['message'],job.error['retryable'])
                error.stage=job.error['stage']
                raise error
            if job.released:raise Fault('STALE_HANDLE','Job result was released')
            if job.metadata.get('model_id'):self.model(uid,job.metadata['model_id'])
            return job.result
        raise Fault('PROTOCOL_ERROR','Unknown job method')

    async def control(self,uid,method,p):
        if uid not in self.options['operators']:raise Fault('UNAUTHORIZED','Caller cannot administer this catalogue')
        return await self.package_control.dispatch(uid,method,p)

    def maintenance(self):
        self.inputs.expire();self.jobs.expire();self.catalogue.refresh()
        for pin in list(self.pins.values()):
            try:
                self.model(pin.uid,pin.model_id)
                lease=pin.conn.leases.get(pin.lease)
                if not lease or lease.session.state!='READY' or pin.expires<time.monotonic():raise Fault('STALE_HANDLE')
                lease.expiry=min(pin.expires,time.monotonic()+self.broker.config['limits']['lease_seconds'])
            except Fault:
                self.broker.release(pin.conn,pin.lease);self.pins.pop(pin.id,None)

    async def close(self):
        await self.jobs.close()
        await self.registrations.close()
        await self.package_control.asset_jobs.close()
        for pin in list(self.pins.values()):self.broker.release(pin.conn,pin.lease)
        if self.native:await self.native.close()
        self.inputs.close()
        if self.state_lock is not None:os.close(self.state_lock);self.state_lock=None


class PackageConnection(Connection):
    def __init__(self,*args,control=False):
        super().__init__(*args);self.version=1;self.control=control

    async def send_v2(self,rid,data=None,error=None):
        payload={'version':2,'request_id':rid,'ok':error is None,'server_instance_id':self.server.instance,
                 'catalogue_generation':self.server.api.catalogue.generation}
        if error:payload['error']=error.public()|{'stage':getattr(error,'stage','RPC')}
        else:payload['data']=data
        try:raw=encode(payload)
        except Fault as error:
            payload.pop('data',None);payload.update(ok=False,error=error.public()|{'stage':'RPC'});raw=encode(payload)
        async with self.lock:
            self.writer.write(raw);await asyncio.wait_for(self.writer.drain(),5)

    async def handle_v2(self,req):
        try:
            timeout=req['timeout_ms'];params=dict(req['params'])
            if req['method'].endswith('.wait') and params.get('wait_ms',0):params['wait_ms']=min(params['wait_ms'],max(0,timeout-250))
            async with asyncio.timeout(timeout/1000):
                value=await self.server.api.dispatch(self.uid,req['method'],params,control=self.control)
            await self.send_v2(req['request_id'],value)
        except TimeoutError:await self.send_v2(req['request_id'],error=Fault('DEADLINE_EXCEEDED','Control RPC timed out; accepted jobs continue'))
        except Exception as e:await self.send_v2(req['request_id'],error=convert_error(e))

    async def run(self):
        try:
            while True:
                req=await receive(self.reader)
                rid=req.get('request_id') if isinstance(req,dict) else None
                if not isinstance(rid,str) or not 1<=len(rid)<=96:break
                if not self.hello:
                    validate_request(req)
                    if req['method']!='hello':raise Fault('PROTOCOL_ERROR','hello required')
                    self.hello=True
                    if 2 in req['params'].get('versions',[]):
                        await super().send(rid,{'protocol_version':2,'capabilities':['natural_inputs','jobs','residency','uploads','package_preparation_v1','json_packages_v1','asset_fd_v1','input_overloads_v1']})
                        self.version=2
                    else:
                        if self.control:raise Fault('PROTOCOL_ERROR','Control endpoint requires protocol 2')
                        await self.handle(req)
                    continue
                if req.get('method')=='hello':raise Fault('PROTOCOL_ERROR','Connection already negotiated')
                if self.version==1:validate_request(req)
                else:
                    exact(req,('version','request_id','method','timeout_ms','params'),('version','request_id','method','timeout_ms','params'))
                    if req['version']!=2 or not integer(req['timeout_ms'],1,30000) or not isinstance(req['method'],str) or not isinstance(req['params'],dict):raise Fault('PROTOCOL_ERROR','Invalid version-2 request')
                if rid in self.tasks:raise Fault('PROTOCOL_ERROR','Duplicate outstanding request')
                if self.version==1 and req['method']=='cancel':
                    target=self.tasks.get(req['params']['request_id'])
                    if target:target.cancel()
                    await super().send(rid,{'state':'cancellation_requested' if target else 'already_terminal'});continue
                if self.version==2 and req['method'] in ('job.cancel','preparation.cancel'):
                    await self.handle_v2(req);continue
                if self.server.request_counts[self.uid]>=self.server.config['limits']['requests_per_uid']:
                    sender=self.send_v2 if self.version==2 else super().send
                    await sender(rid,error=Fault('RESOURCE_EXHAUSTED','Outstanding request quota exceeded'));continue
                self.server.request_counts[self.uid]+=1
                task=asyncio.create_task(self.handle_v2(req) if self.version==2 else self.handle(req));self.tasks[rid]=task
                task.add_done_callback(lambda t,r=rid:self.finished(r,t))
        except (asyncio.IncompleteReadError,ConnectionError,TimeoutError,Fault,ValueError):pass
        finally:
            for task in list(self.tasks.values()):task.cancel()
            await asyncio.gather(*list(self.tasks.values()),return_exceptions=True)
            for token in list(self.leases):self.server.release(self,token)
            self.writer.close()
            with contextlib.suppress(Exception):await self.writer.wait_closed()
            self.server.connections.discard(self)


class PackageSupervisor(Supervisor):
    def __init__(self,config,options):
        super().__init__(config);self.api=PackageAPI(self,options);self.control_server=None;self.api_timer=None

    async def accept(self,reader,writer,control=False):
        sock=writer.get_extra_info('socket');_,uid,_=struct.unpack('3i',sock.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,12))
        if self.closed or str(uid) not in self.config['identities'] or len(self.connections)>=self.config['limits']['max_connections'] or sum(c.uid==uid for c in self.connections)>=self.config['limits']['connections_per_uid']:
            writer.close();await writer.wait_closed();return
        conn=PackageConnection(self,reader,writer,uid,control=control);self.connections.add(conn)
        task=asyncio.current_task();self.connection_tasks.add(task)
        try:await conn.run()
        finally:self.connection_tasks.discard(task)

    async def start(self):
        await super().start()
        path=Path(self.config['socket_path']).with_name('control.sock')
        if path.exists():
            if not path.is_socket() or path.stat().st_uid!=os.geteuid():raise Fault('UNAUTHORIZED','Unsafe control socket')
            probe=socket.socket(socket.AF_UNIX)
            try:probe.connect(str(path));raise Fault('RESOURCE_EXHAUSTED','Control endpoint already active')
            except ConnectionRefusedError:path.unlink()
            finally:probe.close()
        self.control_server=await asyncio.start_unix_server(lambda r,w:self.accept(r,w,True),str(path),limit=262148)
        os.chmod(path,0o600)
        async def maintain():
            while not self.closed:
                self.api.maintenance()
                await self.api.native.maintain()
                await asyncio.sleep(.5)
        self.api_timer=asyncio.create_task(maintain())
        return self

    async def close(self):
        if self.api_timer:self.api_timer.cancel();await asyncio.gather(self.api_timer,return_exceptions=True)
        if self.control_server:
            self.control_server.close()
            for connection in list(self.connections):
                if connection.control:connection.writer.close()
            with contextlib.suppress(TimeoutError):await asyncio.wait_for(self.control_server.wait_closed(),5)
        await self.api.close();await super().close()
        Path(self.config['socket_path']).with_name('control.sock').unlink(missing_ok=True)


def notify_systemd(message):
    address=os.environ.get('NOTIFY_SOCKET')
    if not address:return False
    if address.startswith('@'):address='\0'+address[1:]
    with socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM) as channel:
        channel.connect(address);channel.sendall(message.encode('ascii'))
    return True


async def serve(path):
    options=json.loads(Path(path).read_text())
    exact(options,('version','broker_config','state_dir','operators','natural_runtime','reference_runtime','recipe_root','prepared_packages'),('version','broker_config','state_dir','operators'))
    if options['version']!=2 or not isinstance(options['operators'],list) or any(not integer(v,0,2**32-1) for v in options['operators']):raise Fault('PROTOCOL_ERROR','Invalid appliance configuration')
    config=load_config(options['broker_config'])
    if config['production']:raise Fault('UNAUTHORIZED','Protected system publisher deployment requires separate installation acceptance')
    server=await PackageSupervisor(config,options).start()
    stop=asyncio.Event();loop=asyncio.get_running_loop()
    for sig in (signal.SIGTERM,signal.SIGINT):loop.add_signal_handler(sig,stop.set)
    notify_systemd('READY=1\nSTATUS=Public and control sockets ready')
    try:await stop.wait()
    finally:
        notify_systemd('STOPPING=1')
        await server.close()

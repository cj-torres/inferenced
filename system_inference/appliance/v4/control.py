"""Generic source/preparation/registration control API. Always offline."""
import asyncio,copy,json,os,secrets,shutil,time
from pathlib import Path
from .common import *
from .sources import Sources
from .jobs import PreparationJobs
from ..jobs import TERMINAL, Jobs, Deduplication
from ..stages import run
from .. import florence, clap, ctc_asr, visual_models
from .. import whisper_models
from .. import text_rerankers
from ..recipes import RECIPES
from ..causal_lm import PROFILES as CAUSAL_LMS
from ..masked_lm import CHECKPOINTS as MASKED_LMS
from ..text_encoders import KINDS as TEXT_ENCODERS
from ..recipe_runtime import PACK_FOR_RECIPE, PACK_VERSION

class Control:
    def __init__(self,api):
        self.api=api;self.root=Path(api.options['state_dir']).resolve();self.sources=Sources(self.root);self.jobs=PreparationJobs(self.root)
        self.asset_jobs = Jobs(per_uid=1, total=4)
        self.asset_offers = Deduplication()
        (self.root/'plans').mkdir(exist_ok=True,mode=0o700)

    def status(self,uid):
        from ...hardware import discover
        devices=discover()
        targets=[kind for kind in ('cpu','gpu','npu') if any(d.kind==kind and d.accessible and (kind=='cpu' or self.api.broker.config.get('device_budgets',{}).get(d.id)) for d in devices)]
        installed = self.api.native.runtimes.installed()
        return {'recipe_packs': {'version':PACK_VERSION, 'installed':installed}, 'default_targets':targets,'offline':True,'reference_worker_configured':bool(self.api.options.get('reference_runtime') or installed),
                'limits':{'active_sources_per_uid':4,'active_jobs_per_uid':self.jobs.per_uid,'asset_chunk_bytes':131072,'source_bytes_per_uid':self.sources.quota},
                'active_owned_jobs':sum(j.uid==uid and j.state not in TERMINAL for j in self.jobs.records.values())}

    async def dispatch(self,uid,method,p):
        s=self.sources
        if method=='status':
            status=await self.api.dispatch(uid,method,p)
            status['preparation']['recipe_packs']['root']=str(self.api.native.runtimes.root)
            return status
        if method=='sources.create':
            exact(p,('sources','idempotency_key'),('sources','idempotency_key'));return await asyncio.to_thread(s.create,uid,p['sources'],p['idempotency_key'])
        if method=='sources.inventory.append':
            exact(p,('source_set_id','sequence','entries','idempotency_key'),('source_set_id','sequence','entries','idempotency_key'));return await asyncio.to_thread(s.append,uid,p['source_set_id'],p['sequence'],p['entries'],p['idempotency_key'])
        if method=='sources.inventory.seal':
            exact(p,('source_set_id','inventory_digest','idempotency_key'),('source_set_id','inventory_digest','idempotency_key'));return await asyncio.to_thread(s.seal,uid,p['source_set_id'],p['inventory_digest'],p['idempotency_key'])
        if method=='sources.get':
            exact(p,('source_set_id','cursor','limit'),('source_set_id',));return await asyncio.to_thread(s.describe,uid,p['source_set_id'],p.get('cursor'),p.get('limit',100))
        if method=='sources.release':
            exact(p,('source_set_id','idempotency_key'),('source_set_id','idempotency_key'));return await asyncio.to_thread(s.release,uid,p['source_set_id'],p['idempotency_key'])
        if method == 'assets.offer':
            from .asset_fd import offer
            exact(p, ('upload_id', 'address', 'idempotency_key'), ('upload_id', 'address', 'idempotency_key'))
            return self.asset_offers.call(uid, method, p['idempotency_key'], p, lambda: offer(self, uid, p))
        if method in ('assets.wait', 'assets.result', 'assets.cancel'):
            return await self.api.job_method(uid, method.replace('assets.', 'job.'), p, self.asset_jobs)
        if method=='assets.begin':
            exact(p,('source_set_id','file_id','idempotency_key'),('source_set_id','file_id','idempotency_key'));return await asyncio.to_thread(s.begin,uid,p['source_set_id'],p['file_id'],p['idempotency_key'])
        if method=='assets.chunk':
            exact(p,('upload_id','offset','data_base64'),('upload_id','offset','data_base64'));return await asyncio.to_thread(s.chunk,uid,p['upload_id'],p['offset'],p['data_base64'])
        if method=='assets.commit':
            exact(p,('upload_id','encoded_bytes','sha256','idempotency_key'),('upload_id','encoded_bytes','sha256','idempotency_key'));return await asyncio.to_thread(s.commit,uid,p['upload_id'],p['encoded_bytes'],p['sha256'],p['idempotency_key'])
        if method=='assets.abort':
            exact(p,('upload_id','idempotency_key'),('upload_id','idempotency_key'));return await asyncio.to_thread(s.abort,uid,p['upload_id'],p['idempotency_key'])
        if method=='packages.plan':
            exact(p,('request','idempotency_key'),('request','idempotency_key'));validate(p['request'],'preparation-request')
            source=copy.deepcopy(s.get(uid,p['request']['source_set_id']))
            if source['state']!='SEALED':raise Fault('PROTOCOL_ERROR','Source inventory must be sealed')
            return self.jobs.submit(uid,'PLAN',p['idempotency_key'],{'method':method,**p},lambda job:self.plan(uid,p['request'],source,job))
        if method=='packages.prepare':
            exact(p,('plan_id','idempotency_key'),('plan_id','idempotency_key'));plan=self.read_plan(uid,p['plan_id'])
            if plan['status']!='READY':raise Fault('NEEDS_INPUT','Only a complete READY plan can be prepared')
            return self.jobs.submit(uid,'BUILD',p['idempotency_key'],{'method':method,'timeout_ms':plan['request']['timeout_ms'],**p},lambda job:self.build(uid,plan,job))
        if method=='packages.import':
            exact(p,('source_set_id','manifest_file_id','targets','require_all_targets','timeout_ms','idempotency_key'),('source_set_id','manifest_file_id','targets','require_all_targets','timeout_ms','idempotency_key'))
            validate({'schema_version':1,**{k:p[k] for k in ('source_set_id','targets','require_all_targets','timeout_ms')}},'preparation-request')
            source=copy.deepcopy(s.get(uid,p['source_set_id']))
            return self.jobs.submit(uid,'IMPORT',p['idempotency_key'],{'method':method,**p},lambda job:self.import_package(uid,p,source,job))
        if method=='packages.revalidate':
            exact(p,('model_id','prepared_id','targets','require_all_targets','idempotency_key'),('targets','require_all_targets','idempotency_key'))
            if ('model_id' in p)==('prepared_id' in p):raise Fault('PROTOCOL_ERROR','Select model or prepared handle')
            if 'prepared_id' in p:record=self.api.catalogue.store.prepared(uid,p['prepared_id'])
            else:
                model=self.api.model(uid,p['model_id']);record=None
                for path in sorted((self.root/'prepared').glob('pkg_*.json'),key=lambda p:p.stat().st_mtime,reverse=True):
                    candidate=read(path)
                    if candidate['uid']==uid and candidate['package_id']==model.get('package_id') and candidate.get('preparation_inputs'):record=candidate;break
                if record is None:raise Fault('NEEDS_ASSETS','No retained source/reference inputs for this package')
            if not record.get('preparation_inputs'):raise Fault('NEEDS_ASSETS','Package needs source/reference assets for revalidation')
            return self.jobs.submit(uid,'REVALIDATE',p['idempotency_key'],{'method':method,**p},lambda job:self.revalidate(uid,p,record,job))
        if method=='packages.describe':
            exact(p,('prepared_id','package_id'),())
            if ('prepared_id' in p)==('package_id' in p):raise Fault('PROTOCOL_ERROR','Select a prepared handle or package identity')
            if 'prepared_id' in p:
                r=self.api.catalogue.store.prepared(uid,p['prepared_id']);model=self.api.catalogue.store.load(r['package_id'],r['certificate_ids'])
            else:
                pid=p['package_id'];model=self.api.catalogue.package_models.get(pid)
                if not model:raise Fault('UNAUTHORIZED','Package unavailable')
                self.api.model(uid,model['model_id'])
            return {'package_id':model['package_id'],'model_id':model['model_id'],'manifest':read(Path(model['artifact_path'])/'model.json'),'execution_ids':[v['execution']['execution_id'] for v in model['variants']]}
        if method=='packages.release':
            exact(p,('prepared_id','idempotency_key'),('prepared_id','idempotency_key'))
            return await asyncio.to_thread(self.api.catalogue.store.release,uid,p['prepared_id'],p['idempotency_key'])
        if method=='registration.commit':
            validate(p,'registration-commit')
            r=self.api.catalogue.store.prepared(uid,p['prepared_id']);model=self.api.catalogue.store.load(r['package_id'],r['certificate_ids'])
            builds=await self.api.native.runtime_build(model['recipe'])
            if not any(v['execution']['implementation']==builds for v in model['variants']):raise Fault('REVALIDATION_REQUIRED','Prepared execution no longer matches the serving runtime')
            return await asyncio.to_thread(self.api.catalogue.publish,uid,p['prepared_id'],p['name'],p['name_defaults'],p['expected_name_binding'],p['idempotency_key'])
        if method=='registration.get':
            exact(p,('idempotency_key',),('idempotency_key',));operation(p['idempotency_key'])
            path=self.root/'journals/publication'/(hashlib.sha256(canonical([uid,p['idempotency_key']])).hexdigest()+'.json')
            if not path.exists():return {'state':'NOT_FOUND'}
            d=read(path);return d.get('result',{'state':'COMMITTING'})
        if method=='preparation.resume':
            exact(p,('job_id','idempotency_key'),('job_id','idempotency_key'));old=self.jobs.owned(uid,p['job_id']);args=old.metadata['operation']
            if args['method']=='packages.plan':
                source=copy.deepcopy(s.get(uid,args['request']['source_set_id']))
                # An inspection resume must observe the same byte availability.
                if source['availability_revision']!=old.metadata.get('source_revision',source['availability_revision']):raise Fault('PLAN_CHANGED','Source availability changed; submit a new plan')
                fn=lambda job:self.plan(uid,args['request'],source,job)
            elif args['method']=='packages.prepare':
                plan=self.read_plan(uid,args['plan_id']);fn=lambda job:self.build(uid,plan,job)
            elif args['method']=='packages.import':
                source=copy.deepcopy(s.get(uid,args['source_set_id']));fn=lambda job:self.import_package(uid,args,source,job)
            elif args['method']=='packages.revalidate':
                if 'prepared_id' not in args:raise Fault('NEEDS_INPUT','Resubmit registered-model revalidation explicitly')
                record=self.api.catalogue.store.prepared(uid,args['prepared_id']);fn=lambda job:self.revalidate(uid,args,record,job)
            else:raise Fault('PROTOCOL_ERROR','Job cannot resume')
            return self.jobs.resume(uid,old.id,p['idempotency_key'],fn)
        if method.startswith('preparation.'):
            if method=='preparation.list':
                exact(p,());return {'jobs':[j.public() for j in self.jobs.records.values() if j.uid==uid]}
            return await self.api.job_method(uid,method.replace('preparation.','job.'),{k:v for k,v in p.items() if k!='idempotency_key'},self.jobs)
        if method=='recipes.list':
            exact(p,())
            installed=self.api.native.runtimes.installed()
            return {'recipes':[{'kind':k, 'pack':PACK_FOR_RECIPE.get(v['recipe']),
                                'reference_worker_configured':bool(self.api.options.get('reference_runtime') or PACK_FOR_RECIPE.get(v['recipe']) in installed),
                                **{n:v[n] for n in ('recipe','tasks','settings')}} for k,v in RECIPES.items()]}
        raise Fault('UNSUPPORTED_CAPABILITY','This offline control operation is not implemented; no package manager was invoked')

    def read_plan(self,uid,token):
        owned_token(token,'plan');doc=read(self.root/'plans'/(token+'.json'))
        if doc['uid']!=uid:raise Fault('STALE_HANDLE','Plan unavailable')
        return doc

    async def plan(self,uid,request,source,job):
        job.metadata['source_revision']=source['availability_revision']
        folder=self.root/'staging'/(job.id+'-attempt-'+str(job.metadata.get('attempt',0)));folder.mkdir(parents=True,exist_ok=True,mode=0o700)
        available={f['file_id']:str(self.sources.asset_path(source,f['file_id'])) for f in source['files'] if source['uploads'].get(f['file_id'],{}).get('state')=='VERIFIED'}
        atomic_json(folder/'request.json',{'source':{k:source[k] for k in ('source_set_id','sources','files')},'available':available,'request':request})
        job.phase('INSPECTING')
        await run(self.api.native,job,'system_inference.appliance.v4.planning',['--request',folder/'request.json','--output',folder/'result.json'],runtime=self.api.native.runtime,memory_bytes=512*1024**2,read_dirs=[self.sources.path(source['source_set_id'])],write_dirs=[folder])
        result=read(folder/'result.json')
        if 'error' in result:raise Fault(**result['error'])
        token='plan_'+secrets.token_urlsafe(24)
        if result['status']=='READY':
            for f in result['files']:f['sha256']=source['uploads'][f['file_id']]['sha256']
        doc={**result,'plan_id':token,'uid':uid,'request':request,'source_set_id':source['source_set_id'],'sources':source['sources'],'availability_revision':source['availability_revision']}
        doc['plan_digest']=identity('inferenced-plan-v1',{k:v for k,v in doc.items() if k not in ('uid','plan_id')});atomic_json(self.root/'plans'/(token+'.json'),doc)
        return {k:v for k,v in doc.items() if k not in ('uid','files','request')}|({'selected_files':doc['files']} if doc['status']=='READY' else {})

    async def build(self,uid,plan,job):
        pool=self.api.native;kind=plan['kind'];spec=RECIPES[kind];task=plan['task'];qwen=kind.startswith('qwen-')
        generation, serving_runtime, reference_runtime = pool.runtimes.select(spec['recipe'])
        if not reference_runtime:raise Fault('NEEDS_EXPORT','Install/configure an offline export/reference worker runtime')
        root=self.root/'staging'/(job.id+'-attempt-'+str(job.metadata.get('attempt',0)));root.mkdir(parents=True,exist_ok=True,mode=0o700)
        source=self.sources.get(uid,plan['source_set_id']);acquired=root/'acquired';snapshot=acquired/spec['source'].replace('/','--');snapshot.mkdir(parents=True,exist_ok=True)
        if shutil.disk_usage(root).free<plan['resource_estimate']['additional_disk_bytes']+1024**3:raise Fault('RESOURCE_EXHAUSTED','Insufficient preparation scratch disk')
        job.phase('ASSEMBLING')
        def copy_source():
            import subprocess
            for f in plan['files']:
                dst=snapshot/relative(f['path']);dst.parent.mkdir(parents=True,exist_ok=True)
                src=self.sources.asset_path(source,f['file_id'])
                subprocess.run(['/usr/bin/cp','--reflink=auto','--',str(src),str(dst)],check=True)
                if hash_file(dst)!=f['sha256']:raise Fault('INTEGRITY_MISMATCH','Source bytes changed after planning')
                dst.chmod(0o400)
            origin=plan['sources'][0]['origin']
            atomic_json(snapshot/'acquisition.json',{'version':1,'repository':origin['reference'],'revision':origin['revision'],'files':[{'path':f['path'],'size':f['encoded_bytes'],'sha256':f['sha256']} for f in plan['files']]})
        await asyncio.to_thread(copy_source)
        exported=root/'exported';reference=root/'reference.json';output=root/'prepared.json'
        fixtures = None if kind in (florence.KIND, clap.KIND, *ctc_asr.PROFILES, *CAUSAL_LMS, *MASKED_LMS) or kind in whisper_models.KINDS or kind in (*TEXT_ENCODERS, *text_rerankers.KINDS) else Path(__file__).resolve().parents[1] / 'data/fixtures'
        fixture_args = ['--fixtures', fixtures] if fixtures is not None else []
        fixture_dirs = [fixtures] if fixtures is not None else []
        job.phase('REFERENCE')
        await run(pool,job,'system_inference.appliance.reference_qwen' if qwen else 'system_inference.appliance.reference',
                  (['--task',task] if qwen else [kind])+['--source',snapshot,*fixture_args,'--output',reference],runtime=reference_runtime,memory_bytes=spec.get('preparation_memory_bytes', (18 if qwen else 10)*1024**3),read_dirs=fixture_dirs,write_dirs=[root])
        job.phase('EXPORTING')
        siglip = kind in ('siglip2', 'siglip2-pillow')
        if kind in ctc_asr.PROFILES:
            export_module = 'inferenced_recipe_ctc_asr.export'
            export_args = [kind]
        elif kind == florence.KIND:
            export_module = 'inferenced_recipe_florence2.export'
            export_args = [kind]
        elif kind == clap.KIND:
            export_module = 'inferenced_recipe_clap.export'
            export_args = [kind]
        elif kind in CAUSAL_LMS:
            export_module = 'inferenced_recipe_causal_lm.export'
            export_args = [kind]
        elif kind in MASKED_LMS:
            export_module = 'inferenced_recipe_masked_lm.export'
            export_args = [kind]
        elif kind in TEXT_ENCODERS:
            export_module = 'inferenced_recipe_text_embedding.export'
            export_args = [kind]
        elif kind in text_rerankers.KINDS:
            export_module = 'inferenced_recipe_text_embedding.reranker_export'
            export_args = [kind]
        elif kind in visual_models.PROFILES:
            export_module = 'inferenced_recipe_siglip2.image_export' if kind in visual_models.IMAGE_PROFILES else 'inferenced_recipe_siglip2.clip_export'
            export_args = [kind]
        elif qwen:
            export_module = 'system_inference.appliance.export_qwen'
            export_args = ['--task', task]
        elif siglip:
            export_module = 'system_inference.appliance.export_known'
            export_args = ['siglip2']
        else:
            export_module = 'system_inference.appliance.export_whisper'
            export_args = []
        await run(pool,job,export_module,[*export_args,'--source',snapshot,'--output',exported],
                  runtime=reference_runtime,memory_bytes=spec.get('preparation_memory_bytes', (18 if qwen else 14)*1024**3),write_dirs=[root])
        from ...hardware import discover
        devices={d.kind:d for d in discover() if d.accessible};outcomes={}
        for target in plan['targets']:
            d=devices.get(target)
            if not d or target not in spec.get('targets', ('cpu','gpu')):
                outcomes[target]={'state':'UNAVAILABLE'};continue
            if target=='gpu' and not self.api.broker.config.get('device_budgets',{}).get(d.id):outcomes[target]={'state':'UNAVAILABLE','reason':'No configured device budget'};continue
            job.metadata['validation_device']=target;job.phase('CERTIFYING')
            try:
                await run(pool,job,'system_inference.appliance.prepare',[kind,'--task',task,'--acquired',acquired,'--artifacts',root/'artifacts','--reference',reference,*fixture_args,'--exported',exported,'--device',target,'--output',output],runtime=serving_runtime,memory_bytes=spec.get('preparation_memory_bytes', (18 if qwen else 12)*1024**3),read_dirs=fixture_dirs,write_dirs=[root],device=d if target=='gpu' else None,device_memory_bytes=spec['device_memory_bytes'] if target=='gpu' else 0)
                outcomes[target]={'state':'CERTIFIED'}
            except Fault as error:outcomes[target]={'state':'FAILED','error':error.public()}
        if not output.exists() or plan['require_all_targets'] and any(o['state']!='CERTIFIED' for o in outcomes.values()):raise Fault('NOT_CERTIFIED','Required execution targets did not certify: '+','.join(k for k,v in outcomes.items() if v['state']!='CERTIFIED'))
        model=read(output);model['provenance']=[s['origin'] for s in plan['sources']]
        pool.builds[model['recipe']]=(generation,model['variants'][-1]['execution']['implementation'])
        job.phase('SEALING')
        result=await asyncio.to_thread(self.api.catalogue.store.seal,uid,model)
        record=self.api.catalogue.store.prepared(uid,result['prepared_id'])
        record['preparation_inputs']={'kind':kind,'task':task,'acquired':str(acquired),'exported':str(exported),'reference':str(reference),'fixtures':str(fixtures) if fixtures is not None else None,'provenance':model['provenance']}
        atomic_json(self.root/'prepared'/(record['prepared_id']+'.json'),record)
        return result|{'targets':outcomes}

    async def import_package(self,uid,p,source,job):
        root=self.root/'staging'/(job.id+'-attempt-'+str(job.metadata.get('attempt',0)));folder=root/'package';folder.mkdir(parents=True,exist_ok=True,mode=0o700)
        manifest_path=self.sources.asset_path(source,p['manifest_file_id']);manifest=read(manifest_path,4*1024**2);validate(manifest,'model-manifest')
        entries={f['path']:f for f in source['files']}
        def copy_files():
            import subprocess
            atomic_json(folder/'model.json',manifest)
            for f in manifest['files']:
                path=relative(f['path']);entry=entries.get(path)
                if not entry or entry['encoded_bytes']!=f['encoded_bytes']:raise Fault('NEEDS_ASSETS','A bundle asset is missing from the staged inventory')
                src=self.sources.asset_path(source,entry['file_id']);dst=folder/path;dst.parent.mkdir(parents=True,exist_ok=True)
                subprocess.run(['/usr/bin/cp','--reflink=auto','--',str(src),str(dst)],check=True)
                if hash_file(dst)!=f['sha256']:raise Fault('INTEGRITY_MISMATCH','Bundle asset hash mismatch')
        job.phase('ASSEMBLING');await asyncio.to_thread(copy_files)
        job.phase('VALIDATING')
        # Inline protobuf weights are expanded by ONNX's Python/C++ readers.
        # Reserve for the largest graph instead of a fixed 2 GiB worker that
        # cannot inspect a valid 1.5 GB graph. Admission still uses the common
        # bounded ledger and can reject this reservation before spawning.
        largest=max((entries[n['graph']]['encoded_bytes'] for n in manifest['networks'].values()),default=0)
        validation_memory=max(2*1024**3,((4*largest+512*1024**2+1024**2-1)//1024**2)*1024**2)
        await run(self.api.native,job,'system_inference.appliance.v4.import_worker',['--package',folder,'--output',root/'result.json'],runtime=self.api.native.runtimes.select(manifest['recipe']['id'])[1],memory_bytes=validation_memory,write_dirs=[root])
        result=read(root/'result.json')
        if 'error' in result:raise Fault(**result['error'])
        model=result['model'];variants={}
        # Reuse only locally issued evidence for identical verified semantics and
        # payloads; an importer can never upload its own authoritative certificate.
        for existing in self.api.catalogue.package_models.values():
            if existing['model_id']!=model['model_id'] or existing['artifact_id']!=model['artifact_id']:continue
            self.api.model(uid,existing['model_id'])
            for v in existing['variants']:
                if v['execution']['device']['type'] in p['targets']:variants[v['execution']['execution_id']]=v
        if not variants:raise Fault('NEEDS_ASSETS','A new bundle requires local source/reference validation; use inference prepare with its source assets')
        build=await self.api.native.runtime_build(model['recipe'])
        model['variants']=[v for v in variants.values() if v['execution']['implementation']==build]
        certified={v['execution']['device']['type'] for v in model['variants']}
        if not certified or p['require_all_targets'] and set(p['targets'])-certified:raise Fault('REVALIDATION_REQUIRED','Bundle requires fresh local execution evidence for requested targets')
        job.phase('SEALING');return await asyncio.to_thread(self.api.catalogue.store.seal,uid,model)

    async def revalidate(self,uid,p,record,job):
        inputs=record['preparation_inputs'];kind=inputs['kind'];root=self.root/'staging'/(job.id+'-attempt-'+str(job.metadata.get('attempt',0)));root.mkdir(parents=True,exist_ok=True,mode=0o700)
        from ...hardware import discover
        devices={d.kind:d for d in discover() if d.accessible};outcomes={};output=root/'prepared.json'
        spec=RECIPES[kind]
        serving_runtime=self.api.native.runtimes.select(spec['recipe'])[1]
        fixtures = inputs.get('fixtures')
        if kind == 'whisper' and fixtures and not (Path(fixtures) / 'whisper-cases.json').is_file():
            # Pre-split records may point at an earlier core installation.
            fixtures = None
        fixture_args = ['--fixtures', fixtures] if fixtures else []
        read_dirs = [Path(inputs['acquired']).parent]
        if fixtures:
            read_dirs.append(fixtures)
        for target in p['targets']:
            d=devices.get(target)
            if not d or target not in spec.get('targets', ('cpu','gpu')):outcomes[target]={'state':'UNAVAILABLE'};continue
            job.phase('CERTIFYING')
            try:
                await run(self.api.native,job,'system_inference.appliance.prepare',[kind,'--task',inputs['task'],'--acquired',inputs['acquired'],'--artifacts',root/'artifacts','--reference',inputs['reference'],*fixture_args,'--exported',inputs['exported'],'--device',target,'--output',output],runtime=serving_runtime,memory_bytes=spec.get('preparation_memory_bytes', (18 if kind.startswith('qwen-') else 12)*1024**3),read_dirs=read_dirs,write_dirs=[root],device=d if target=='gpu' else None,device_memory_bytes=RECIPES[kind]['device_memory_bytes'] if target=='gpu' else 0)
                outcomes[target]={'state':'CERTIFIED'}
            except Fault as error:outcomes[target]={'state':'FAILED','error':error.public()}
        if not output.exists() or p['require_all_targets'] and any(v['state']!='CERTIFIED' for v in outcomes.values()):raise Fault('NOT_CERTIFIED','Requested targets did not revalidate')
        model=read(output);model['provenance']=inputs['provenance'];old=self.api.catalogue.store.load(record['package_id'])
        if model['model_id']!=old['model_id']:raise Fault('SEMANTIC_CHANGE','Revalidation produced different model semantics')
        result=await asyncio.to_thread(self.api.catalogue.store.seal,uid,model)
        new=self.api.catalogue.store.prepared(uid,result['prepared_id']);new['preparation_inputs']=inputs;atomic_json(self.root/'prepared'/(new['prepared_id']+'.json'),new)
        self.api.native.builds.pop(model['recipe'],None)
        if p.get('model_id'):
            for name,binding in list(self.api.catalogue.snapshot['names'].items()):
                if binding['package_id']==record['package_id']:
                    await asyncio.to_thread(self.api.catalogue.publish,uid,result['prepared_id'],name,binding['defaults'],binding,'revalidate-'+job.id+'-'+name)
        return result|{'targets':outcomes}

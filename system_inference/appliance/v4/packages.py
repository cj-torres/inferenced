"""Immutable portable model.json packages and compact atomic catalogue."""
import copy,os,secrets,shutil,threading,time
from pathlib import Path
from .common import *


def manifest_for(model):
    recipe=model['recipe']
    doc={'schema_version':1,'task':model['task'],'recipe':{'id':recipe,'version':'1'},'contract':model['contract'],
         'processors':{'input':{'id':recipe+'.input','version':'1','assets':[f['path'] for f in model['artifact_manifest'] if not f['path'].startswith('onnx/')],'settings':model['contract']['settings']},
                       'output':{'id':recipe+'.output','version':'1','assets':[],'settings':{}}},
         'procedure':{'id':recipe+'.procedure','version':'1'},'networks':{role:{'graph':path} for role,path in model['networks'].items()},
         'files':[{'path':f['path'],'encoded_bytes':f['size'],'sha256':f['sha256']} for f in model['artifact_manifest']],
         'provenance':model.get('provenance',[{'provider':'local','reference':model['source']['repository'],'revision':model['source']['revision']}]),
         'model_id':model['model_id'],'artifact_id':model['artifact_id']}
    if model.get('vector_space_id'):doc['vector_space_id']=model['vector_space_id']
    doc['package_id']=identity('inferenced-package-v1',doc)
    validate(doc,'model-manifest');return doc


def runtime_model(manifest,path,variants=()):
    return {'model_id':manifest['model_id'],'package_id':manifest['package_id'],'artifact_id':manifest['artifact_id'],
            'state':'APPROVED','task':manifest['task'],'recipe':manifest['recipe']['id'],'contract':manifest['contract'],
            'source':{'provider':manifest['provenance'][0]['provider'],'repository':manifest['provenance'][0]['reference'],'revision':manifest['provenance'][0]['revision']} if manifest['provenance'] else {},
            'provenance':manifest['provenance'],'vector_space_id':manifest.get('vector_space_id'),
            'artifact_manifest':[{'path':f['path'],'size':f['encoded_bytes'],'sha256':f['sha256']} for f in manifest['files']],
            'artifact_path':str(path),'networks':{k:v['graph'] for k,v in manifest['networks'].items()},'variants':list(variants)}

class Packages:
    def __init__(self,root):
        self.root=Path(root).resolve();self.lock=threading.RLock()
        for name in ('packages','certificates','prepared','staging','journals/publication'): (self.root/name).mkdir(parents=True,exist_ok=True,mode=0o700)

    def path(self,package_id):
        if not isinstance(package_id,str) or not re.fullmatch('sha256:[0-9a-f]{64}',package_id):raise Fault('PROTOCOL_ERROR','Invalid package identity')
        return self.root/'packages'/package_id.split(':')[1]

    def seal(self,uid,model):
        doc=manifest_for(model);path=self.path(doc['package_id'])
        with self.lock:
            if not path.exists():
                stage=self.root/'staging'/('seal-'+secrets.token_hex(16));stage.mkdir(mode=0o700)
                try:
                    import subprocess
                    for f in doc['files']:
                        relative(f['path']);src=Path(model['artifact_path'])/f['path'];dst=stage/f['path'];dst.parent.mkdir(parents=True,exist_ok=True)
                        if src.is_symlink() or src.stat().st_size!=f['encoded_bytes']:raise Fault('INTEGRITY_MISMATCH','Package source changed')
                        subprocess.run(['/usr/bin/cp','--reflink=auto','--',str(src),str(dst)],check=True)
                        if hash_file(dst)!=f['sha256']:raise Fault('INTEGRITY_MISMATCH','Package payload changed')
                        dst.chmod(0o400)
                        fd=os.open(dst,os.O_RDONLY|os.O_NOFOLLOW);os.fsync(fd);os.close(fd)
                    atomic_json(stage/'model.json',doc);(stage/'model.json').chmod(0o400)
                    for directory in sorted([p for p in stage.rglob('*') if p.is_dir()],key=lambda p:len(p.parts),reverse=True):fsync_dir(directory)
                    fsync_dir(stage);os.rename(stage,path);fsync_dir(path.parent)
                finally:
                    if stage.exists():shutil.rmtree(stage)
            else:
                if read(path/'model.json',4*1024**2)!=doc:raise Fault('INTEGRITY_MISMATCH','Sealed manifest conflicts')
            certificate_ids=[]
            for variant in model['variants']:
                cert={'schema_version':1,'model_id':model['model_id'],'artifact_id':model['artifact_id'],'variant':variant}
                cid=identity('inferenced-certificate-v1',cert)
                atomic_json(self.root/'certificates'/(cid.split(':')[1]+'.json'),cert);certificate_ids.append(cid)
            token='pkg_'+secrets.token_urlsafe(24)
            record={'prepared_id':token,'uid':uid,'package_id':doc['package_id'],'certificate_ids':certificate_ids,'created_at':time.time(),'state':'PREPARED'}
            atomic_json(self.root/'prepared'/(token+'.json'),record)
            return {'prepared_id':token,'package_id':doc['package_id'],'model_id':doc['model_id'],'artifact_id':doc['artifact_id'],
                    'state':'PREPARED','execution_ids':[v['execution']['execution_id'] for v in model['variants']]}

    def prepared(self,uid,token):
        owned_token(token,'pkg')
        try:r=read(self.root/'prepared'/(token+'.json'))
        except FileNotFoundError:raise Fault('STALE_HANDLE','Prepared package unavailable') from None
        if r['uid']!=uid or r.get('released'):raise Fault('STALE_HANDLE','Prepared package unavailable')
        return r

    def release(self,uid,token,key):
        operation(key);owned_token(token,'pkg')
        with self.lock:
            path=self.root/'prepared'/(token+'.json')
            try:record=read(path)
            except FileNotFoundError:raise Fault('STALE_HANDLE','Prepared package unavailable') from None
            if record['uid']!=uid:raise Fault('STALE_HANDLE','Prepared package unavailable')
            record['released']=True;atomic_json(path,record)
            return {'released':True,'prepared_id':token,'package_retained':True}

    def load(self,package_id,certificate_ids=()):
        path=self.path(package_id)
        try:doc=read(path/'model.json',4*1024**2)
        except FileNotFoundError:raise Fault('MISSING_ASSET','Package manifest is missing') from None
        validate(doc,'model-manifest')
        if doc['package_id']!=package_id or identity('inferenced-package-v1',{k:v for k,v in doc.items() if k!='package_id'})!=package_id:raise Fault('INTEGRITY_MISMATCH','Package manifest changed')
        variants=[]
        for cid in certificate_ids:
            cert=read(self.root/'certificates'/(cid.split(':')[1]+'.json'))
            if identity('inferenced-certificate-v1',cert)!=cid or cert['model_id']!=doc['model_id'] or cert['artifact_id']!=doc['artifact_id']:raise Fault('INTEGRITY_MISMATCH','Certificate identity mismatch')
            variants.append(cert['variant'])
        return runtime_model(doc,path,variants)


class CompactCatalogue:
    def __init__(self,root,*,legacy=None):
        self.root=Path(root).resolve();self.path=self.root/'catalogue.json';self.store=Packages(root);self.lock=threading.RLock()
        self.legacy=legacy or {'models':{},'names':{},'grants':{}};self.document=None;self.error=None;self.snapshot=None;self.stat=None;self.package_errors={}
        if not self.path.exists():atomic_json(self.path,{'schema_version':1,'generation':1,'packages':{},'models':{},'names':{},'executions':{},'grants':[]})
        self.refresh(required=True)

    @property
    def generation(self):return self.snapshot['generation']

    def refresh(self,required=False):
        with self.lock:
            try:
                st=self.path.stat();stamp=(st.st_mtime_ns,st.st_size)
                if not required and self.stat==stamp and not self.package_errors:return
                snap=read(self.path);validate(snap,'catalogue')
                if self.snapshot and (snap['generation']<self.generation or snap['generation']==self.generation and snap!=self.snapshot):raise Fault('INTEGRITY_MISMATCH','Catalogue generation regressed')
                doc={'version':3,'generation':snap['generation'],'models':copy.deepcopy(self.legacy['models']),'names':copy.deepcopy(self.legacy['names']),'grants':copy.deepcopy(self.legacy['grants']),'name_defaults':{}}
                packages={};package_errors={}
                for pid,record in snap['packages'].items():
                    certs=[e['certificate_id'] for e in snap['executions'].values() if pid in e['package_ids'] and e['state']=='ACTIVE']
                    try:
                        model=self.store.load(pid,certs)
                        if record['model_id']!=model['model_id'] or record['artifact_id']!=model['artifact_id'] or hash_file(self.store.path(pid)/'model.json')!=record['manifest_sha256']:raise Fault('INTEGRITY_MISMATCH','Catalogue package reference mismatch')
                        packages[pid]=model
                    except (Fault,OSError,ValueError) as error:
                        package_errors[pid]=getattr(error,'code','MISSING_ASSET')
                for mid,record in snap['models'].items():
                    if any(pid not in snap['packages'] or snap['packages'][pid]['model_id']!=mid for pid in record['package_ids']):raise Fault('INTEGRITY_MISMATCH','Invalid model package reference')
                    valid=next((packages[pid] for pid in record['package_ids'] if pid in packages),None)
                    model=copy.deepcopy(valid) if valid else {'model_id':mid,'package_id':record['package_ids'][0]}
                    model['state']='APPROVED' if record['state']=='ACTIVE' else 'REVOKED';doc['models'][mid]=model
                for name,binding in snap['names'].items():
                    if binding['package_id'] not in snap['packages'] or snap['packages'][binding['package_id']]['model_id']!=binding['model_id'] or binding['model_id'] not in snap['models']:raise Fault('INTEGRITY_MISMATCH','Invalid name reference')
                    doc['names'][name]=binding['model_id'];doc['name_defaults'][name]=binding['defaults']
                for grant in snap['grants']:
                    if any(mid not in snap['models'] for mid in grant['model_ids']):raise Fault('INTEGRITY_MISMATCH','Invalid caller grant')
                    doc['grants'][str(grant['uid'])]=sorted(set(doc['grants'].get(str(grant['uid']),[]))|set(grant['model_ids']))
                self.snapshot,self.document,self.package_models,self.stat=snap,doc,packages,stamp;self.package_errors=package_errors;self.error=None
            except Exception as error:
                self.error=getattr(error,'code','CATALOGUE_RELOAD_FAILED')
                if required:raise

    def resolve(self,uid,reference,*,allow_revoked=False):
        self.refresh();mid=self.document['names'].get(reference,reference)
        if mid not in self.document['models'] or mid not in self.document['grants'].get(str(uid),[]):raise Fault('UNAUTHORIZED','Model unavailable for this caller')
        pid=self.snapshot['names'][reference]['package_id'] if reference in self.snapshot['names'] else self.document['models'][mid].get('package_id')
        if pid in self.package_errors:raise Fault(self.package_errors[pid],'This registered package is unavailable; other packages remain usable')
        if reference in self.snapshot['names']:model=self.package_models[pid]
        else:model=self.document['models'][mid]
        if self.document['models'][mid]['state']!='APPROVED' and not allow_revoked:raise Fault('NOT_CERTIFIED','Model is revoked')
        return copy.deepcopy(model)

    def summaries(self,uid):
        rows=[]
        for name in sorted(self.document['names']):
            try:model=self.resolve(uid,name,allow_revoked=True)
            except Fault as error:
                binding=self.snapshot['names'].get(name)
                if binding and binding['model_id'] in self.document['grants'].get(str(uid),[]):rows.append({'name':name,'model_id':binding['model_id'],'package_id':binding['package_id'],'state':'REGISTERED','runtime_state':'UNAVAILABLE','error':error.code})
                continue
            rows.append({'name':name,'model_id':model['model_id'],'package_id':model.get('package_id'),'task':model['task'],'state':'REGISTERED','runtime_state':'CHECKED_AT_LOAD','source':model.get('source'),'legacy_profile_id':model.get('legacy_profile_id')})
        return rows

    def publish(self,uid,prepared_id,name,defaults,expected,key):
        operation(key)
        args={'prepared_id':prepared_id,'name':name,'name_defaults':defaults,'expected_name_binding':expected,'idempotency_key':key};validate(args,'registration-commit')
        keyhash=hashlib.sha256(canonical([uid,key])).hexdigest();journal=self.root/'journals/publication'/(keyhash+'.json');fingerprint=hashlib.sha256(canonical(args)).hexdigest()
        with self.lock:
            if journal.exists():
                record=read(journal)
                if record['fingerprint']!=fingerprint:raise Fault('PROTOCOL_ERROR','Publication key reused')
                self.refresh(required=True)
                if record.get('result'):return record['result']
                if self.generation>=record['new_generation'] and self.snapshot['names'].get(name)==record['binding']:
                    record['result']=record['intended_result'];atomic_json(journal,record);return record['result']
            prepared=self.store.prepared(uid,prepared_id);model=self.store.load(prepared['package_id'],prepared['certificate_ids'])
            if not model['variants']:raise Fault('NOT_CERTIFIED','Package has no compatible local execution')
            self.refresh(required=True);snap=copy.deepcopy(self.snapshot);pid=model['package_id'];mid=model['model_id'];binding={'model_id':mid,'package_id':pid,'defaults':defaults};old=snap['names'].get(name)
            if old!=binding and old!=expected:raise Fault('NAME_CONFLICT','Name binding changed or already exists')
            if name in self.legacy['names'] and name not in snap['names']:raise Fault('NAME_CONFLICT','Name is reserved by the legacy catalogue')
            snap['packages'][pid]={'model_id':mid,'artifact_id':model['artifact_id'],'manifest_sha256':hash_file(self.store.path(pid)/'model.json')}
            record=snap['models'].setdefault(mid,{'package_ids':[],'state':'ACTIVE'})
            if pid not in record['package_ids']:record['package_ids'].append(pid)
            if model.get('vector_space_id'):record['vector_space_id']=model['vector_space_id']
            snap['names'][name]=binding
            for cid,variant in zip(prepared['certificate_ids'],model['variants']):
                eid=variant['execution']['execution_id'];entry=snap['executions'].get(eid)
                if entry:
                    if pid not in entry['package_ids']:entry['package_ids'].append(pid)
                    entry['certificate_id']=cid
                else:snap['executions'][eid]={'model_id':mid,'artifact_id':model['artifact_id'],'package_ids':[pid],'certificate_id':cid,'state':'ACTIVE'}
            grant=next((g for g in snap['grants'] if g['uid']==uid),None)
            if grant is None:grant={'uid':uid,'model_ids':[]};snap['grants'].append(grant)
            if mid not in grant['model_ids']:grant['model_ids'].append(mid)
            if snap!=self.snapshot:snap['generation']+=1
            validate(snap,'catalogue')
            if len(canonical(snap))>16*1024**2:raise Fault('RESOURCE_EXHAUSTED','Catalogue size limit')
            result={'registered':True,'state':'REGISTERED','name':name,'prepared_id':prepared_id,'package_id':pid,'model_id':mid,'artifact_id':model['artifact_id'],'catalogue_generation':snap['generation'],'caller_access':True,'execution_ids':[v['execution']['execution_id'] for v in model['variants']]}
            record={'uid':uid,'fingerprint':fingerprint,'old_generation':self.generation,'new_generation':snap['generation'],'binding':binding,'intended_result':result}
            atomic_json(journal,record);atomic_json(self.path,snap);self.refresh(required=True);record['result']=result;atomic_json(journal,record);return result

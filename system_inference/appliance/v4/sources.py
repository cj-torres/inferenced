"""Provider-independent durable model asset staging. No network code."""
import base64,copy,hashlib,os,secrets,shutil,threading,time
from pathlib import Path
from .common import *

class Sources:
    def __init__(self,root,*,quota=128*1024**3):
        self.root=Path(root)/'sources';self.root.mkdir(parents=True,exist_ok=True,mode=0o700)
        self.lock=threading.RLock();self.quota=quota

    def path(self,token):return self.root/owned_token(token,'src')

    def get(self,uid,token,*,released_ok=False):
        try:doc=read(self.path(token)/'source.json')
        except FileNotFoundError:raise Fault('STALE_HANDLE','Source unavailable') from None
        if doc['uid']!=uid:raise Fault('STALE_HANDLE','Source unavailable')
        if not released_ok and (doc.get('released') or doc['expires_at']<time.time()):raise Fault('STALE_HANDLE','Source expired or released')
        # Each acknowledged write fsyncs the byte object. Recover the exact
        # transfer offset from its durable length; no second JSON fsync is
        # required for every 128 KiB of a multi-gigabyte model.
        for u in doc['uploads'].values():
            if u['state']=='UPLOADING':
                st=(self.path(token)/'assets'/u['upload_id']).stat()
                if st.st_size>u['size']:raise Fault('INTEGRITY_MISMATCH','Asset exceeds its reserved length')
                u['offset']=st.st_size
        return doc

    def save(self,doc):atomic_json(self.path(doc['source_set_id'])/'source.json',doc)

    def mutate(self,uid,token,key,args,fn,*,released_ok=False):
        operation(key)
        with self.lock:
            doc=self.get(uid,token,released_ok=released_ok);old=doc['operations'].get(key);fingerprint=hashlib.sha256(canonical(args)).hexdigest()
            if old:
                if old['fingerprint']!=fingerprint:raise Fault('PROTOCOL_ERROR','Operation key reused with changed arguments')
                return old['result']
            if len(doc['operations'])>=10000:raise Fault('RESOURCE_EXHAUSTED','Source operation journal is full')
            result=fn(doc)
            doc['operations'][key]={'fingerprint':fingerprint,'result':result}
            doc['expires_at']=min(doc['created_at']+7*86400,time.time()+86400)
            self.save(doc);return result

    def create(self,uid,sources,key):
        operation(key)
        # Validate descriptor syntax using an otherwise minimally valid inventory.
        validate({'schema_version':1,'sources':sources,'files':[{'file_id':'probe','source_key':sources[0]['source_key'] if sources else '', 'path':'probe','encoded_bytes':0}]},'source-inventory')
        if len({s['source_key'] for s in sources})!=len(sources):raise Fault('PROTOCOL_ERROR','Duplicate source key')
        with self.lock:
            own=[];all_docs=[]
            for p in self.root.glob('src_*/source.json'):
                d=read(p);all_docs.append(d)
                if d['uid']==uid:own.append(d)
            fingerprint=hashlib.sha256(canonical(sources)).hexdigest()
            for d in own:
                if d['create_key']==key:
                    if d['create_fingerprint']!=fingerprint:raise Fault('PROTOCOL_ERROR','Operation key reused')
                    self.get(uid,d['source_set_id']);return {'source_set_id':d['source_set_id'],'state':d['state']}
            active=[d for d in all_docs if not d.get('released') and d['expires_at']>time.time()]
            if len(active)>=16 or sum(d['uid']==uid for d in active)>=4:raise Fault('RESOURCE_EXHAUSTED','Source session quota exceeded')
            # Retained journals are separately bounded; no silent deduplication loss.
            if len(all_docs)>=256:raise Fault('RESOURCE_EXHAUSTED','Source journal retention quota exceeded')
            token='src_'+secrets.token_urlsafe(24);folder=self.path(token);folder.mkdir(mode=0o700);(folder/'assets').mkdir(mode=0o700)
            d={'source_set_id':token,'uid':uid,'sources':sources,'files':[],'sequence':0,'state':'OPEN','created_at':time.time(),'expires_at':time.time()+86400,'create_key':key,'create_fingerprint':fingerprint,'operations':{},'uploads':{},'availability_revision':0}
            self.save(d);return {'source_set_id':token,'state':'OPEN'}

    @staticmethod
    def inventory_digest(doc):
        return hashlib.sha256(canonical({'schema_version':1,'sources':sorted(doc['sources'],key=lambda s:s['source_key']),'files':sorted(doc['files'],key=lambda f:(f['source_key'],f['path']))})).hexdigest()

    def append(self,uid,token,sequence,entries,key):
        def apply(d):
            if d['state']!='OPEN' or type(sequence)is not int or sequence!=d['sequence'] or not isinstance(entries,list) or not 1<=len(entries)<=128:raise Fault('PROTOCOL_ERROR','Invalid inventory sequence/state')
            files=d['files']+entries
            validate({'schema_version':1,'sources':d['sources'],'files':files},'source-inventory')
            source_keys={s['source_key'] for s in d['sources']};ids=set();paths=set()
            for f in files:
                relative(f['path']);pair=(f['source_key'],f['path'])
                if f['source_key'] not in source_keys or f['file_id'] in ids or pair in paths:raise Fault('PROTOCOL_ERROR','Duplicate or unbound inventory entry')
                ids.add(f['file_id']);paths.add(pair)
            if len(canonical(files))>16*1024**2:raise Fault('INPUT_LIMIT','Inventory metadata too large')
            d['files']=files;d['sequence']+=1
            return {'sequence':sequence,'total_entries':len(files),'inventory_digest':self.inventory_digest(d)}
        return self.mutate(uid,token,key,{'method':'append','sequence':sequence,'entries':entries},apply)

    def seal(self,uid,token,checksum,key):
        def apply(d):
            if not d['files'] or self.inventory_digest(d)!=checksum:raise Fault('INTEGRITY_MISMATCH','Inventory digest mismatch')
            d['state']='SEALED';d['inventory_digest']=checksum
            return {'source_set_id':token,'state':'SEALED','inventory_digest':checksum}
        return self.mutate(uid,token,key,{'method':'seal','digest':checksum},apply)

    def describe(self,uid,token,cursor=0,limit=100):
        with self.lock:
            d=self.get(uid,token)
            try:offset=int(cursor or 0)
            except (ValueError,TypeError):raise Fault('PROTOCOL_ERROR','Invalid source cursor') from None
            if not integer(offset,0,8192) or not integer(limit,1,100):raise Fault('PROTOCOL_ERROR','Invalid source page')
            rows=[]
            for f in d['files'][offset:offset+limit]:
                u=d['uploads'].get(f['file_id'],{})
                rows.append({**f,**{k:u[k] for k in ('upload_id','offset','state','sha256') if k in u}})
            return {k:d[k] for k in ('source_set_id','sources','state','expires_at','availability_revision')}|{'files':rows,'next_cursor':str(offset+limit) if offset+limit<len(d['files']) else None}

    def stored_assets(self, uid, documents, entry):
        """Charge unique verified inodes once and find a matching owned snapshot."""
        charged = set()
        reserved = 0
        match = None
        checksum = entry.get('upstream_sha256')
        for doc in documents:
            if doc['uid'] != uid:
                continue
            for upload in doc['uploads'].values():
                size = upload['size']
                if upload['state'] != 'VERIFIED':
                    reserved += size
                    continue
                path = self.path(doc['source_set_id']) / 'assets' / owned_token(upload['upload_id'], 'asset')
                try:
                    st = path.lstat()
                except FileNotFoundError:
                    reserved += size
                    continue
                if not stat.S_ISREG(st.st_mode) or st.st_uid != os.geteuid() or st.st_mode & 0o222 or st.st_size != size:
                    reserved += size
                    continue
                inode = (st.st_dev, st.st_ino)
                if inode not in charged:
                    charged.add(inode)
                    reserved += size
                if checksum is not None and upload['sha256'] == checksum and size == entry['encoded_bytes']:
                    match = path
        return reserved, match

    def begin(self,uid,token,file_id,key):
        def apply(d):
            if d['state']!='SEALED':raise Fault('PROTOCOL_ERROR','Seal source inventory before transferring')
            f=next((f for f in d['files'] if f['file_id']==file_id),None)
            if not f:raise Fault('PROTOCOL_ERROR','Unknown inventory file')
            if file_id in d['uploads']:
                u=d['uploads'][file_id];return {'source_set_id':token,'upload_id':u['upload_id'],'offset':u['offset'],'state':u['state']}
            docs=[read(p) for p in self.root.glob('src_*/source.json')]
            own_bytes, match = self.stored_assets(uid, docs, f)
            size = f['encoded_bytes']
            if own_bytes + (0 if match else size) > self.quota or sum(u['size'] for u in d['uploads'].values()) + size > self.quota:
                raise Fault('RESOURCE_EXHAUSTED', 'Model staging quota exceeded')
            upload = 'asset_' + secrets.token_urlsafe(24)
            asset_dir = self.path(token) / 'assets'
            if match:
                os.link(match, asset_dir / upload, follow_symlinks=False)
                fsync_dir(asset_dir)
                d['uploads'][file_id] = {'upload_id': upload, 'state':'VERIFIED', 'offset':size, 'size':size,
                                         'sha256': f['upstream_sha256'], 'last':None}
                d['availability_revision'] += 1
                return {'source_set_id':token, 'upload_id':upload, 'offset':size, 'state':'VERIFIED'}
            partial=[(x['uid'],u) for x in docs for u in x['uploads'].values() if u['state']=='UPLOADING']
            if len(partial)>=16 or sum(who==uid for who,_ in partial)>=4:raise Fault('RESOURCE_EXHAUSTED','Concurrent asset upload limit')
            reserved=sum(max(0,u['size']-u['offset']) for x in docs for u in x['uploads'].values() if u['state']=='UPLOADING')
            if shutil.disk_usage(self.root).free<reserved+f['encoded_bytes']+1024**3:raise Fault('RESOURCE_EXHAUSTED','Insufficient model staging disk capacity')
            fd=os.open(self.path(token)/'assets'/upload,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600);os.fsync(fd);os.close(fd);fsync_dir(self.path(token)/'assets')
            d['uploads'][file_id]={'upload_id':upload,'size':f['encoded_bytes'],'offset':0,'state':'UPLOADING','last':None}
            return {'source_set_id':token,'upload_id':upload,'offset':0,'state':'UPLOADING'}
        return self.mutate(uid,token,key,{'method':'begin','file_id':file_id},apply)

    def upload(self,uid,upload_id):
        owned_token(upload_id,'asset')
        for p in self.root.glob('src_*/source.json'):
            d=read(p)
            if d['uid']!=uid:continue
            for file_id,u in d['uploads'].items():
                if u['upload_id']==upload_id:
                    fresh=self.get(uid,d['source_set_id']);return fresh,file_id,fresh['uploads'][file_id]
        raise Fault('STALE_HANDLE','Asset transfer unavailable')

    def chunk(self,uid,upload_id,offset,encoded):
        if not isinstance(encoded,str) or len(encoded)>174764:raise Fault('INPUT_LIMIT','Asset chunk too large')
        try:data=base64.b64decode(encoded,validate=True)
        except Exception:raise Fault('PROTOCOL_ERROR','Invalid base64') from None
        if not 1<=len(data)<=131072 or not integer(offset,0,64*1024**3):raise Fault('PROTOCOL_ERROR','Invalid asset offset/size')
        with self.lock:
            d,file_id,u=self.upload(uid,upload_id);checksum=hashlib.sha256(data).hexdigest()
            if offset+len(data)==u['offset'] and u['offset']>0:
                with (self.path(d['source_set_id'])/'assets'/upload_id).open('rb') as previous:
                    previous.seek(offset)
                    if previous.read(len(data))==data:return {'offset':u['offset']}
            if u['state']!='UPLOADING' or offset!=u['offset'] or offset+len(data)>u['size']:raise Fault('PROTOCOL_ERROR','Asset offset or state conflict')
            fd=os.open(self.path(d['source_set_id'])/'assets'/upload_id,os.O_WRONLY|os.O_NOFOLLOW)
            with os.fdopen(fd,'r+b') as f:
                f.seek(offset);f.write(data);f.truncate(offset+len(data));f.flush();os.fsync(f.fileno())
            u.update(offset=offset+len(data),last={'offset':offset,'size':len(data),'sha256':checksum})
            return {'offset':u['offset']}

    def commit(self,uid,upload_id,size,checksum,key):
        with self.lock:
            d,file_id,u=self.upload(uid,upload_id);token=d['source_set_id']
            def apply(d):
                u=d['uploads'][file_id];f=next(f for f in d['files'] if f['file_id']==file_id)
                path=self.path(token)/'assets'/upload_id
                if type(size)is not int or size!=u['size'] or u['offset']!=size or hash_file(path)!=checksum or f.get('upstream_sha256',checksum)!=checksum:raise Fault('INTEGRITY_MISMATCH','Asset bytes/digest differ from declared snapshot')
                u.update(state='VERIFIED',sha256=checksum);path.chmod(0o400);d['availability_revision']+=1
                return {'asset_id':upload_id,'file_id':file_id,'state':'VERIFIED','sha256':checksum,'encoded_bytes':size}
            return self.mutate(uid,token,key,{'method':'commit','upload_id':upload_id,'size':size,'sha256':checksum},apply)

    def asset_path(self,d,file_id):
        u=d['uploads'].get(file_id)
        if not u or u['state']!='VERIFIED':raise Fault('NEEDS_ASSETS','Required source bytes have not been transferred')
        return self.path(d['source_set_id'])/'assets'/u['upload_id']

    def release(self,uid,token,key):
        # Durable source bytes remain until reference-aware garbage collection.
        return self.mutate(uid,token,key,{'method':'release'},lambda d:(d.update(released=True) or {'released':True,'retained_for_recovery':True}),released_ok=True)

    def abort(self,uid,upload_id,key):
        with self.lock:
            d,file_id,u=self.upload(uid,upload_id);token=d['source_set_id']
            if u['state']=='VERIFIED':raise Fault('PROTOCOL_ERROR','Verified assets may be referenced by a plan; release their source instead')
            path=self.path(token)/'assets'/upload_id
            def apply(doc):
                # Persist the tombstone before unlink; repeating after a crash
                # completes reclamation without reviving an upload.
                doc['uploads'][file_id].update(state='ABORTED',size=0,offset=0)
                return {'aborted':True,'upload_id':upload_id}
            result=self.mutate(uid,token,key,{'method':'abort','upload_id':upload_id},apply)
            path.unlink(missing_ok=True);fsync_dir(path.parent)
            return result|{'disk_reclaimed':not path.exists()}

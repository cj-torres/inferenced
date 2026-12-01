"""Generic durable source and package API; no provider or model dependencies."""
import base64,hashlib,os,secrets,socket,stat,time
from pathlib import Path
from .protocol import Fault
from .codec import canonical

def default_recipe_root(release):
    """Location shared by the per-user daemon and its matching acquisition client."""
    data_home = Path(os.environ.get('XDG_DATA_HOME', ''))
    if not data_home.is_absolute():
        data_home = Path.home() / '.local/share'
    return data_home / 'inferenced' / 'recipes' / ('v' + release)


class Packages:
    def __init__(self,api):
        self.api=api
        if 'package_preparation_v1' not in api.capabilities:raise Fault('UNSUPPORTED_CAPABILITY','Daemon lacks offline package preparation')

    def default_targets(self):
        targets=self.api.call('status').get('preparation',{}).get('default_targets')
        if not isinstance(targets,list) or not targets or any(t not in ('cpu','gpu','npu') for t in targets):raise Fault('UNSUPPORTED_CAPABILITY','Daemon does not advertise preparation targets')
        return targets

    def source(self,sources,files,key):
        d=self.api.call('sources.create',{'sources':sources,'idempotency_key':key+'.create'})
        token=d['source_set_id']
        state=self.api.call('sources.get',{'source_set_id':token})
        if state['state']=='SEALED':return token
        checksum=None
        for index in range(0,len(files),128):
            result=self.api.call('sources.inventory.append',{'source_set_id':token,'sequence':index//128,'entries':files[index:index+128],'idempotency_key':key+'.inventory.'+str(index//128)})
            checksum=result['inventory_digest']
        if checksum is None:raise Fault('NEEDS_ASSETS','Source inventory is empty')
        self.api.call('sources.inventory.seal',{'source_set_id':token,'inventory_digest':checksum,'idempotency_key':key+'.seal'})
        return token

    def file_state(self,token,file_id):
        cursor=None
        while True:
            d=self.api.call('sources.get',{'source_set_id':token,**({'cursor':cursor} if cursor else {})})
            for f in d['files']:
                if f['file_id']==file_id:return f
            cursor=d['next_cursor']
            if cursor is None:raise Fault('PROTOCOL_ERROR','Daemon source inventory lost a file')

    def upload_descriptor(self, stream, upload, entry, progress):
        # The socket carries one already-open descriptor. Neither endpoint accepts
        # a client-supplied server filesystem path. Authenticate the daemon pid/uid
        # against the established control connection before handing over the fd.
        address = 'inferenced.asset.' + secrets.token_hex(24)
        expected = self.api.socket.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            listener.bind('\0' + address)
            listener.listen(1)
            listener.settimeout(10)
            job = self.api.call('assets.offer', {'upload_id':upload, 'address':address, 'idempotency_key':secrets.token_hex(16)})
            channel, _ = listener.accept()
            with channel:
                peer = channel.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
                if peer != expected:
                    raise Fault('UNAUTHORIZED', 'Unexpected descriptor-transfer peer')
                socket.send_fds(channel, [b'F'], [stream.fileno()])
        result = self.wait(job['job_id'], timeout=7200, prefix='assets')
        if result.get('state') != 'VERIFIED' or result.get('encoded_bytes') != entry['encoded_bytes']:
            raise Fault('PROTOCOL_ERROR', 'Daemon returned an incomplete descriptor transfer')
        if progress:
            progress({'stage':'TRANSFER','path':entry['path'],'completed_bytes':result['encoded_bytes'],'total_bytes':entry['encoded_bytes']})
        return result

    def upload(self,token,entry,path,key,progress=None):
        response=self.api.call('assets.begin',{'source_set_id':token,'file_id':entry['file_id'],'idempotency_key':key+'.begin'})
        state=self.file_state(token,entry['file_id'])
        if state.get('state')=='VERIFIED':return state
        fd=os.open(path,os.O_RDONLY)
        with os.fdopen(fd,'rb') as f:
            before=os.fstat(f.fileno())
            if not stat.S_ISREG(before.st_mode) or before.st_size!=entry['encoded_bytes']:raise Fault('SOURCE_CHANGED','Source is not a regular file with the pinned size')
            if before.st_size >= 8 * 1024**2 and 'asset_fd_v1' in self.api.capabilities:
                return self.upload_descriptor(f, response['upload_id'], entry, progress)
            hasher=hashlib.sha256();offset=state['offset'];left=offset
            while left:
                data=f.read(min(left,1024**2))
                if not data:raise Fault('SOURCE_CHANGED','Source shortened while resuming')
                hasher.update(data);left-=len(data)
            while data:=f.read(131072):
                hasher.update(data)
                d=self.api.call('assets.chunk',{'upload_id':response['upload_id'],'offset':offset,'data_base64':base64.b64encode(data).decode('ascii')},timeout_ms=30000)
                offset=d['offset']
                if progress:progress({'stage':'TRANSFER','path':entry['path'],'completed_bytes':offset,'total_bytes':entry['encoded_bytes']})
            after=os.fstat(f.fileno())
            if (before.st_size,before.st_mtime_ns,before.st_ctime_ns)!=(after.st_size,after.st_mtime_ns,after.st_ctime_ns):raise Fault('SOURCE_CHANGED','Source changed during transfer')
        return self.api.call('assets.commit',{'upload_id':response['upload_id'],'encoded_bytes':offset,'sha256':hasher.hexdigest(),'idempotency_key':key+'.commit'},timeout_ms=30000)

    def wait(self,job_id,timeout=7200,progress=None,*,prefix='preparation'):
        deadline=time.monotonic()+timeout;revision=0
        while time.monotonic()<deadline:
            left=max(1,int((deadline-time.monotonic())*1000))
            state=self.api.call(prefix+'.wait',{'job_id':job_id,'after_revision':revision,'wait_ms':min(20000,max(0,left-500))},timeout_ms=min(25000,left))
            if state['revision']!=revision and progress:progress({'stage':state['state'],'job_id':job_id})
            revision=state['revision']
            if state['state'] in ('SUCCEEDED','FAILED','CANCELLED','DEADLINE_EXCEEDED'):
                return self.api.call(prefix+'.result',{'job_id':job_id})
        raise Fault('DEADLINE_EXCEEDED','Stopped waiting; the owned preparation job may continue')

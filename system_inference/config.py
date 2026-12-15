"""Strict local service configuration, with protected production ownership."""
import json
import os
import pathlib
import stat
from .protocol import Fault, exact, integer, strict_loads

DEFAULTS = {'memory_bytes':32 * 1024**3,'max_sessions':2,'idle_seconds':600,'lease_seconds':300,
 'max_connections':16,'connections_per_uid':4,'requests_per_uid':8,'queue_total':64,
 'queue_bytes':8388608,'threads':2,'load_timeout_seconds':60,'background_memory_reserve':536870912,
 'background_cpu_pressure':20,'worker_cooldown_seconds':5,'cancel_grace_ms':500,'device_memory_reserve':536870912}

LIMIT_MAX = {
    "cancel_grace_ms": 5000, "max_sessions": 16,
    "max_connections": 128, "connections_per_uid": 32, "requests_per_uid": 64,
    "queue_total": 1024, "queue_bytes": 67108864, "threads": 8,
    "load_timeout_seconds": 120, "lease_seconds": 3600,
}

def protected(path, root=False, directory=False):
    p=pathlib.Path(path)
    for part in [p,*p.parents]:
        s=part.lstat()
        if stat.S_ISLNK(s.st_mode) or (root and s.st_uid!=0) or s.st_mode&0o022:
            raise Fault('UNAUTHORIZED','Protected path ownership or permissions invalid')
    if directory and not p.is_dir(): raise Fault('PROTOCOL_ERROR','Expected directory')

def protected_interpreter(path):
    """Check every OS-venv link before resolving it, including its ancestors."""
    p=pathlib.Path(path)
    for _ in range(40):
        protected(p.parent,root=True,directory=True)
        info=p.lstat()
        if not stat.S_ISLNK(info.st_mode):
            protected(p,root=True)
            if not stat.S_ISREG(info.st_mode):raise Fault('UNAUTHORIZED','Interpreter must be a regular executable')
            return
        if info.st_uid!=0:raise Fault('UNAUTHORIZED','Interpreter link must be root-owned')
        target=os.readlink(p)
        if '..' in target.split('/'):raise Fault('UNAUTHORIZED','Interpreter link escapes its protected path')
        p=pathlib.Path(target) if os.path.isabs(target) else p.parent/target
    raise Fault('UNAUTHORIZED','Interpreter link chain is invalid')

def load_config(path):
    p=pathlib.Path(path).absolute()
    if p.stat().st_size>262144: raise Fault('PROTOCOL_ERROR','Config too large')
    return validate_config(strict_loads(p.read_text()), p)

def validate_config(document, p):
    """Validate a broker document without expanding defaults in the caller’s copy."""
    fields=('version','production','socket_path','registry_path','state_dir','runtime_python','runtime_roots','identities','limits','warm_profiles','sandbox_helper','device_budgets','provider_runtimes')
    exact(document,fields,fields[:8])
    d = document.copy()
    if type(d['version']) is not int or d['version']!=1 or type(d['production']) is not bool: raise Fault('PROTOCOL_ERROR','Invalid config version/profile')
    for k in ('socket_path','registry_path','state_dir','runtime_python'):
        if not isinstance(d[k],str) or not pathlib.Path(d[k]).is_absolute() or '\x00' in d[k]: raise Fault('PROTOCOL_ERROR','Invalid config path')
    if not isinstance(d['runtime_roots'],list) or not d['runtime_roots']: raise Fault('PROTOCOL_ERROR','No runtime mounts')
    for r in d['runtime_roots']:
        if not isinstance(r,str) or not pathlib.Path(r).is_absolute() or r!=os.path.normpath(r) or str(pathlib.Path(r).resolve()) in ('/','/home','/etc','/var','/run','/root') or not pathlib.Path(r).exists():
            raise Fault('PROTOCOL_ERROR','Invalid runtime mount')
    if not isinstance(d['identities'],dict) or not d['identities']: raise Fault('PROTOCOL_ERROR','No authorized identities')
    for uid,v in d['identities'].items():
        if not uid.isdecimal(): raise Fault('PROTOCOL_ERROR','Identity must be Unix UID')
        exact(v,('profiles','purposes','classes'),('profiles','purposes','classes'))
        if not isinstance(v['profiles'],list) or any(not isinstance(x,str) for x in v['profiles']): raise Fault('PROTOCOL_ERROR','Invalid profile allowlist')
        for k,allowed in [('purposes',{'query','document','run'}),('classes',{'interactive','background'})]:
            if not isinstance(v[k],list) or not v[k] or any(x not in allowed for x in v[k]): raise Fault('PROTOCOL_ERROR','Invalid identity rules')
    runtimes=d.get('provider_runtimes',{})
    allowed_providers={'CPUExecutionProvider','CUDAExecutionProvider','OpenVINOExecutionProvider'}
    if not isinstance(runtimes,dict) or set(runtimes)-allowed_providers:raise Fault('PROTOCOL_ERROR','Unsupported provider runtime mapping')
    for provider,runtime in runtimes.items():
        exact(runtime,('python','roots'),('python','roots'))
        if not isinstance(runtime['python'],str) or not pathlib.Path(runtime['python']).is_absolute() or not pathlib.Path(runtime['python']).is_file():raise Fault('PROTOCOL_ERROR','Provider interpreter unavailable')
        if not isinstance(runtime['roots'],list) or not 1<=len(runtime['roots'])<=8:raise Fault('PROTOCOL_ERROR','Invalid provider runtime roots')
        for value in runtime['roots']:
            if not isinstance(value,str) or not pathlib.Path(value).is_absolute() or str(pathlib.Path(value).resolve()) in ('/','/home','/etc','/var','/run','/root') or not pathlib.Path(value).is_dir():raise Fault('PROTOCOL_ERROR','Invalid provider runtime mount')
        if d['production']:
            base='/opt/system-inference/runtimes/'+provider+'/venv'
            if runtime!={'python':base+'/bin/python','roots':[base]}:raise Fault('PROTOCOL_ERROR','Production provider runtime must use its immutable dedicated directory')
            protected(pathlib.Path(base),root=True);protected_interpreter(runtime['python'])
    d['provider_runtimes']=runtimes
    budgets=d.get('device_budgets',{})
    if not isinstance(budgets,dict) or len(budgets)>16 or any(not isinstance(k,str) or not 1<=len(k)<=128 or not integer(v,64*1024**2,2**40) for k,v in budgets.items()):raise Fault('PROTOCOL_ERROR','Invalid device budgets')
    d['device_budgets']=budgets
    limits=d.get('limits',{})
    exact(limits,DEFAULTS)
    for k,v in limits.items():
        if not integer(v,0 if k=='background_cpu_pressure' else 1,2**40): raise Fault('PROTOCOL_ERROR','Invalid limit')
    d['limits']=DEFAULTS|limits
    if any(d['limits'][k]>maxval for k,maxval in LIMIT_MAX.items()): raise Fault('PROTOCOL_ERROR','Limit exceeds hard bound')
    if d['limits']['threads']!=2: raise Fault('PROTOCOL_ERROR','This release certifies two CPU threads')
    if not isinstance(d.get('warm_profiles',[]),list) or any(not isinstance(v,str) for v in d.get('warm_profiles',[])): raise Fault('PROTOCOL_ERROR','Invalid warm profile list')
    d.setdefault('warm_profiles',[])
    d.setdefault('sandbox_helper','/usr/bin/bwrap')
    if d['sandbox_helper'] not in ('/usr/bin/bwrap','/opt/system-inference/libexec/bwrap'):raise Fault('PROTOCOL_ERROR','Unsupported sandbox helper')
    if d['production']:
        if os.geteuid()==0: raise Fault('UNAUTHORIZED','Supervisor must run unprivileged')
        protected(p,root=True)
        if d['sandbox_helper']!='/opt/system-inference/libexec/bwrap':raise Fault('PROTOCOL_ERROR','Production requires the private sandbox helper')
        protected(d['sandbox_helper'],root=True)
        if d['runtime_roots']!=['/opt/system-inference/venv'] or d['runtime_python']!='/opt/system-inference/venv/bin/python':raise Fault('PROTOCOL_ERROR','Production requires the dedicated immutable runtime')
        for r in [d['registry_path'],*d['runtime_roots']]:protected(pathlib.Path(r),root=True)
        protected_interpreter(d['runtime_python'])
    return d

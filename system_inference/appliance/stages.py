"""Bounded acquisition/export/reference subprocesses for operator jobs."""
from __future__ import annotations
import asyncio
import contextlib
import os
from pathlib import Path
import secrets
import signal
import sys
from ..protocol import Fault
from ..worker_launch import code_mount, module_command


async def run(pool,job,module,arguments,*,runtime,memory_bytes,read_dirs=(),write_dirs=(),network=False,device=None,device_memory_bytes=0):
    if network:raise Fault('UNSUPPORTED_CAPABILITY','The daemon never runs network acquisition stages')
    broker=pool.api.broker
    command=['/usr/bin/bwrap','--unshare-user','--unshare-pid','--unshare-ipc','--unshare-uts','--die-with-parent','--new-session','--clearenv','--proc','/proc','--dev','/dev','--tmpfs','/tmp']
    if not network:command+=['--unshare-net']
    else:
        for path in ('/etc/resolv.conf','/etc/hosts'):
            if Path(path).exists():command+=['--ro-bind',path,path]
    if device is not None:
        from ..backends import backend_for
        execution={'provider':device.provider,'provider_options':{'device_id':device.index},'device':{'id':device.id}}
        for mode,path in backend_for(execution).device_mounts(execution):
            command+=['--dev-bind' if mode=='device' else '--ro-bind',path,path]
    for path in dict.fromkeys(['/usr','/bin','/sbin','/lib','/lib64','/etc/ld.so.cache','/etc/alternatives','/etc/ssl/certs',*runtime['roots'],*map(str,read_dirs)]):
        if Path(path).exists():command+=['--ro-bind',path,path]
    for directory in write_dirs:
        path=Path(directory).resolve();path.mkdir(parents=True,exist_ok=True,mode=0o700)
        command+=['--bind',str(path),str(path)]
    environment={'PATH':'/usr/bin:/bin','HOME':'/tmp','USER':'inference','LOGNAME':'inference','XDG_CACHE_HOME':'/tmp/cache','TORCHINDUCTOR_CACHE_DIR':'/tmp/torchinductor',
                 'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'4','TOKENIZERS_PARALLELISM':'false','HF_HUB_DISABLE_XET':'1','HF_HUB_DISABLE_TELEMETRY':'1','PYTHONDONTWRITEBYTECODE':'1'}
    if not network:environment.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    environment['SYSTEM_INFERENCE_ISOLATED_WORKER']='1'
    environment['SYSTEM_INFERENCE_HOST_UID']=str(os.getuid())
    for key,value in environment.items():command+=['--setenv',key,value]
    command += [*code_mount(), '--chdir', '/tmp', *module_command(runtime['python'], module), *map(str,arguments)]
    gate='import os,sys;gate=os.read(0,1);sys.exit(71) if gate!=b"1" else os.execv(sys.argv[1],sys.argv[1:])'
    async with broker.lock:
        device_key=None
        if device is not None:
            occupied=sum(v['bytes'] for v in pool.stage_devices.values() if v['device']==device.id)
            occupied+=sum(w.variant['device_memory_bytes'] for w in pool.sessions.values() if (w.state in ('READY','LOADING') or w.device_reclamation_pending) and w.entry['execution']['device']['id']==device.id)
            occupied+=sum(w.entry.get('device_memory_bytes',0) for w in broker.sessions.values() if (w.state in ('READY','LOADING') or w.device_reclamation_pending) and w.entry['execution']['device'].get('id')==device.id)
            if not device.memory_free or device.memory_free<device_memory_bytes+512*1024**2 or occupied+device_memory_bytes>broker.config.get('device_budgets',{}).get(device.id,0):
                raise Fault('RESOURCE_EXHAUSTED','Preparation GPU memory is unavailable',True)
        room = broker.worker_memory_room()
        if memory_bytes > room:
            raise Fault('RESOURCE_EXHAUSTED','Preparation exceeds the effective service memory budget')
        while sum(h.memory_bytes for h in broker.resources.handles.values() if not h.removed)+memory_bytes > room:
            idle=[w for w in [*pool.sessions.values(),*broker.sessions.values()] if broker.evictable(w)]
            if not idle:raise Fault('RESOURCE_EXHAUSTED','Preparation is waiting for unreserved model memory',True)
            await min(idle,key=lambda w:w.last_used).kill(graceful=True)
        handle=broker.resources.reserve('preparation-'+secrets.token_hex(16),memory_bytes,pids=192)
        if device is not None:
            device_key=handle.key;pool.stage_devices[device_key]={'device':device.id,'bytes':device_memory_bytes,'pids':set(),'pending':False}
    process=None;readers=[]
    async def drain(stream):
        total=0
        while data:=await stream.read(65536):
            total+=len(data)
            if total>4*1024**2:raise Fault('OUTPUT_LIMIT','Preparation diagnostics exceeded their byte budget')
        return total
    async def observe():
        from ..hardware import process_memory
        from ..server import descendant_pids
        peak=0
        while process.returncode is None:
            if device_key:
                record=pool.stage_devices[device_key];record['pids']|=descendant_pids(process.pid)
                allocations=await asyncio.to_thread(process_memory)
                if allocations is None:raise Fault('BACKEND_UNAVAILABLE','Preparation GPU accounting is unavailable')
                used=sum(allocations.get(pid,{}).get(device.id,0) for pid in record['pids']);peak=max(peak,used)
                if used>device_memory_bytes:raise Fault('RESOURCE_EXHAUSTED','Preparation exceeded its GPU reservation')
            await asyncio.sleep(.2)
        usage=broker.resources.usage(handle)
        resource={'ram_peak_bytes':usage.get('memory_peak_bytes'),'gpu_peak_bytes':peak,'contained':handle.contained}
        job.metadata['last_stage_resources']=resource
        job.metadata['stage_resources']=(job.metadata.get('stage_resources',[])+[{'stage':job.state,'module':module,**resource}])[-32:]
    try:
        process=await asyncio.create_subprocess_exec(sys.executable,'-I','-c',gate,*command,stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE,start_new_session=True)
        broker.resources.attach(handle,process.pid)
        process.stdin.write(b'1');await process.stdin.drain();process.stdin.close()
        readers=[asyncio.create_task(drain(process.stdout)),asyncio.create_task(drain(process.stderr))]
        waiter=asyncio.create_task(process.wait())
        tasks=[waiter,*readers,asyncio.create_task(observe())]
        try:
            done,_=await asyncio.wait(tasks,return_when=asyncio.FIRST_EXCEPTION)
            for task in done:task.result()
            if process.returncode:
                if broker.resources.usage(handle).get('memory_events',{}).get('oom_kill',0):
                    raise Fault('RESOURCE_EXHAUSTED','The isolated '+job.state.lower()+' stage exceeded its memory reservation')
                raise Fault('PREPARATION_FAILED','The isolated '+job.state.lower()+' stage failed; no model was published')
        finally:
            for task in tasks:
                if not task.done():task.cancel()
            await asyncio.gather(*tasks,return_exceptions=True)
    finally:
        if process and process.returncode is None:
            with contextlib.suppress(Exception):broker.resources.kill(handle)
            with contextlib.suppress(ProcessLookupError):os.killpg(process.pid,signal.SIGKILL)
            with contextlib.suppress(Exception):await asyncio.wait_for(process.wait(),3)
        if not handle.removed:
            with contextlib.suppress(Exception):broker.resources.remove(handle)
        if device_key:
            pool.stage_devices[device_key]['pending']=True

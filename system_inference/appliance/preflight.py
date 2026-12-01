"""Job-scoped input inspection with no model loaded and no network access."""
from pathlib import Path
import json,shutil
from .catalogue import atomic_json
from .validation import parts
from .stages import run
from ..protocol import Fault


async def inspect(pool,uid,value,job,runtime):
    xs=parts(value);workload={'text_bytes':sum(len(p['text'].encode('utf-8')) for p in xs if p['type']=='text'),'media':[],
        'items':len(value['input'].get('items',[])) or 1,'candidates':len(value['input'].get('candidates',[])),
        'max_new_tokens':value.get('options',{}).get('max_new_tokens',128)}
    selected=[p for p in xs if p['type']!='text']
    if not selected:return workload
    root=Path(pool.api.options['state_dir']).resolve()/'input-probes'/job.id;root.mkdir(parents=True,exist_ok=True,mode=0o700)
    files=[];request=[]
    for part in selected:
        blob=pool.api.inputs.owned(uid,part['blob_id'],committed=True,job_id=job.id)
        files.append(blob.path.resolve());request.append({'path':str(blob.path.resolve()),'part':part})
    atomic_json(root/'request.json',request)
    try:
        job.phase('INSPECTING_INPUT')
        await run(pool,job,'system_inference.appliance.probe_command',['--request',root/'request.json','--output',root/'result.json'],runtime=runtime,memory_bytes=256*1024**2,read_dirs=files,write_dirs=[root])
        result=json.loads((root/'result.json').read_text())
        if 'error' in result:raise Fault(**result['error'])
        workload.update(result);return workload
    finally:shutil.rmtree(root,ignore_errors=True)

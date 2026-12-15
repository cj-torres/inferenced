"""Installed standalone daemon and local package lifecycle terminal clients."""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import secrets
import sys

from inference_client import API, Fault
from inference_client.packages import Packages


def daemon(argv=None):
    parser = argparse.ArgumentParser(prog='inferenced')
    parser.add_argument('--config', required=True)
    args = parser.parse_args(argv)

    from ..service import serve

    asyncio.run(serve(args.config))
    return 0


def local_inventory(root):
    root = Path(root).resolve()
    if not root.is_dir():
        raise Fault('PROTOCOL_ERROR', 'Source must be a local directory')
    files = []
    for entry in sorted(root.rglob('*')):
        if entry.is_symlink():
            raise Fault('PROTOCOL_ERROR', 'Local package must contain regular files, not symbolic links')
        if entry.is_file():
            relative_path = entry.relative_to(root).as_posix()
            digest = hashlib.sha256(relative_path.encode()).hexdigest()
            files.append({
                'file_id': 'f_' + digest[:40],
                'source_key': 'main',
                'path': relative_path,
                'encoded_bytes': entry.stat().st_size,
            })
    if len(files) > 8192:
        raise Fault('INPUT_LIMIT', 'Local file inventory exceeds limit')
    return root, files


def progress(value):print(json.dumps(value),file=sys.stderr,flush=True)


def transfer_local(packages,directory,key,*,bundle=False,request=None,timeout=7200):
    root,files=local_inventory(directory)
    sources=[{'source_key':'main','origin':{'provider':'local','reference':root.name,'revision':'snapshot-'+key}}]
    token=packages.source(sources,files,key);byid={f['file_id']:f for f in files};bypath={f['path']:f for f in files}
    if bundle:
        if 'model.json' not in bypath:raise Fault('NEEDS_INPUT','Bundle directory requires model.json')
        manifest=json.loads((root/'model.json').read_text())
        selected=['model.json']+[f['path'] for f in manifest['files']]
        for path in selected:
            if path not in bypath:raise Fault('NEEDS_ASSETS','Bundle file missing: '+path)
            entry=bypath[path];packages.upload(token,entry,root/path,key+'.'+entry['file_id'])
        args={'source_set_id':token,'manifest_file_id':bypath['model.json']['file_id'],'targets':request.get('targets') or packages.default_targets(),'require_all_targets':request.get('require_all_targets',False),'timeout_ms':int(timeout*1000),'idempotency_key':key+'.import'}
        job=packages.api.call('packages.import',args);return packages.wait(job['job_id'],timeout,progress)
    request={**request,'schema_version':1,'source_set_id':token,'timeout_ms':int(timeout*1000),'targets':request.get('targets') or packages.default_targets(),'require_all_targets':request.get('require_all_targets',False)}
    for round_ in range(16):
        job=packages.api.call('packages.plan',{'request':request,'idempotency_key':key+'.plan.'+str(round_)})
        result=packages.wait(job['job_id'],timeout,progress)
        if result['status']=='READY':break
        if result['status']=='NEEDS_INPUT':raise Fault('NEEDS_INPUT','Required fields: '+','.join(result['required_fields']))
        for wanted in result['required_assets']:
            entry=byid[wanted['file_id']];packages.upload(token,entry,root/entry['path'],key+'.'+entry['file_id'])
    else:raise Fault('PLAN_STALLED','Local preparation did not converge')
    job=packages.api.call('packages.prepare',{'plan_id':result['plan_id'],'idempotency_key':key+'.prepare'})
    return packages.wait(job['job_id'],timeout,progress)


def main(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    commands={'register','preparation','recipes','prepare','revalidate'}
    from ..cli import parser as natural_parser
    p=natural_parser()
    sub=next(a for a in p._actions if isinstance(a,argparse._SubParsersAction))
    for obsolete in ('serve','add','update','resume'):
        sub.choices.pop(obsolete,None)
    q=sub.add_parser('register');q.add_argument('prepared_id',nargs='?');q.add_argument('--bundle');q.add_argument('--name',required=True);q.add_argument('--timeout',type=float,default=7200)
    q=sub.add_parser('prepare');q.add_argument('directory');q.add_argument('--recipe', help='Installed recipe ID or path to a JSON preparation request');q.add_argument('--task');q.add_argument('--target',action='append',choices=['cpu','gpu','npu']);q.add_argument('--timeout',type=float,default=7200)
    q=sub.add_parser('revalidate');q.add_argument('model');q.add_argument('--device',choices=['cpu','gpu','npu']);q.add_argument('--timeout',type=float,default=7200)
    q=sub.add_parser('preparation');q.add_argument('job_id',nargs='?');q.add_argument('--wait',action='store_true');q.add_argument('--timeout',type=float,default=7200)
    sub.add_parser('recipes')
    from . import config_cli
    config_cli.add_commands(sub.add_parser("config", help="Inspect and edit per-user settings"))
    args=p.parse_args(argv)
    if args.command == "config":
        return config_cli.main(args)
    if args.command not in commands:
        from ..cli import main as natural
        return natural(argv)
    try:
        if hasattr(args,'timeout') and not 0<args.timeout<=86400:raise Fault('PROTOCOL_ERROR','Timeout must be positive and at most 24 hours')
        with API(args.socket,control=True) as api:
            packages=Packages(api);key=secrets.token_hex(16)
            if args.command=='register':
                if bool(args.prepared_id)==bool(args.bundle):raise Fault('PROTOCOL_ERROR','Choose a prepared handle or --bundle directory')
                prepared=transfer_local(packages,args.bundle,key,bundle=True,request={},timeout=args.timeout)['prepared_id'] if args.bundle else args.prepared_id
                result=api.call('registration.commit',{'prepared_id':prepared,'name':args.name,'name_defaults':{},'expected_name_binding':None,'idempotency_key':key+'.register'},timeout_ms=30000)
            elif args.command=='prepare':
                from ..recipes import RECIPES
                request={}
                if args.recipe:
                    if args.recipe in {row['recipe'] for row in RECIPES.values()}:
                        request={'recipe_id': args.recipe}
                    else:
                        request=json.loads(Path(args.recipe).read_text())
                if args.task:request['task']=args.task
                if args.target:request['targets']=args.target
                result=transfer_local(packages,args.directory,key,request=request,timeout=args.timeout)
            elif args.command=='revalidate':
                job=api.call('packages.revalidate',{'model_id':args.model,'targets':[args.device] if args.device else packages.default_targets(),'require_all_targets':bool(args.device),'idempotency_key':key})
                result=packages.wait(job['job_id'],args.timeout,progress)
            elif args.command=='recipes':result=api.call('recipes.list')
            elif args.job_id:result=packages.wait(args.job_id,args.timeout,progress) if args.wait else api.call('preparation.get',{'job_id':args.job_id})
            else:result=api.call('preparation.list')
        print(json.dumps(result));return 0
    except Fault as error:print(json.dumps({'ok':False,'error':error.public()}),file=sys.stderr);return {'NEEDS_INPUT':3,'NEEDS_ASSETS':3,'NEEDS_ADAPTER':4,'REVALIDATION_REQUIRED':4,'UNAUTHORIZED':5,'RESOURCE_EXHAUSTED':6}.get(error.code,7)
    except (OSError,ValueError,KeyError) as error:print(json.dumps({'ok':False,'error':{'code':'PROTOCOL_ERROR','message':type(error).__name__}}),file=sys.stderr);return 2
if __name__=='__main__':raise SystemExit(main())

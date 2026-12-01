"""Terminal interface; all inference and model processing happens in the daemon."""
from __future__ import annotations
import argparse
import asyncio
import copy
import contextlib
import json
import os
from pathlib import Path
import secrets
import stat
import sys
import time
from .client import API,APIError
from inference_client.protocol import Fault as ClientFault
from ..protocol import Fault

EXIT_CODES={'NEEDS_INPUT':3,'NEEDS_ADAPTER':4,'NEEDS_EXPORT':4,'NOT_CERTIFIED':4,'UNSUPPORTED_FORMAT':4,
 'UNSUPPORTED_MODALITY':4,'UNAUTHORIZED':5,'RESOURCE_EXHAUSTED':6,'INPUT_LIMIT':6,'CANCELLED':8,
 'SERVICE_UNAVAILABLE':9,'DEADLINE_EXCEEDED':10,'PROTOCOL_ERROR':2,'NAME_CONFLICT':2}


def ttl(value):
    try:
        multiplier={'s':1,'m':60,'h':3600}.get(value[-1],1)
        number=int(value[:-1] if value[-1] in 'smh' else value)*multiplier
        if not 60<=number<=86400:raise ValueError()
        return number
    except (ValueError,IndexError):raise argparse.ArgumentTypeError('TTL must be 1m to 24h') from None


def parser():
    root=argparse.ArgumentParser(prog='inference',description='Local model registration, residency and natural-input inference')
    root.add_argument('--socket');root.add_argument('--json',action='store_true')
    sub=root.add_subparsers(dest='command',required=True)
    def command(name):
        p=sub.add_parser(name)
        p.add_argument('--socket',default=argparse.SUPPRESS)
        p.add_argument('--json',action='store_true',default=argparse.SUPPRESS)
        return p
    p=command('serve');p.add_argument('--config',required=True)
    for name in ('models','formats','status'):command(name)
    p=command('inspect');p.add_argument('model');p.add_argument('--resolved',action='store_true')
    p=command('load');p.add_argument('model');p.add_argument('--timeout',type=float,default=600);p.add_argument('--device',choices=['auto','cpu','gpu','npu']);p.add_argument('--ttl',type=ttl,default=1800);p.add_argument('--cpu-graph-fallback',choices=['allow','deny']);p.add_argument('--detach',action='store_true')
    p=command('unload');p.add_argument('model',nargs='?');p.add_argument('--pin')
    p=command('add');p.add_argument('source',nargs='?');p.add_argument('--name');p.add_argument('--revision');p.add_argument('--recipe');p.add_argument('--detach',action='store_true');p.add_argument('--non-interactive',action='store_true');p.add_argument('--timeout',type=float,default=600)
    p=command('update');p.add_argument('name');p.add_argument('--revision');p.add_argument('--overlay');p.add_argument('--proposal');p.add_argument('--expected-generation',type=int);p.add_argument('--timeout',type=float,default=1800)
    mode=p.add_mutually_exclusive_group(required=True);mode.add_argument('--preview',action='store_true');mode.add_argument('--activate',action='store_true')
    for name in ('infer','embed','score','transcribe','generate'):
        p=command(name);p.add_argument('model');p.add_argument('--input');p.add_argument('--jsonl',action='store_true');p.add_argument('--text');p.add_argument('--text-file');p.add_argument('--image',action='append',default=[]);p.add_argument('--audio');p.add_argument('--video');p.add_argument('--candidate',action='append',default=[])
        p.add_argument('--device',choices=['auto','cpu','gpu','npu']);p.add_argument('--cpu-graph-fallback',choices=['allow','deny']);p.add_argument('--purpose',choices=['query','document'],default='query');p.add_argument('--pin');p.add_argument('--timeout',type=float,default=600);p.add_argument('--detach',action='store_true');p.add_argument('--max-new-tokens',type=int);p.add_argument('--temperature',type=float,default=0);p.add_argument('--language');p.add_argument('--timestamps',action='store_true')
    p=command('jobs');p.add_argument('--registration',action='store_true')
    p=command('resume');p.add_argument('job');p.add_argument('--set',action='append',default=[]);p.add_argument('--detach',action='store_true');p.add_argument('--timeout',type=float,default=600)
    for name in ('wait','cancel'):
        p=command(name);p.add_argument('job');p.add_argument('--registration',action='store_true');p.add_argument('--timeout',type=float,default=600)
    return root


def bounded_text(path, maximum=262144):
    descriptor=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
    with os.fdopen(descriptor,'rb') as stream:
        metadata=os.fstat(stream.fileno())
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_size>maximum:
            raise Fault('INPUT_LIMIT','Input text must be a bounded regular file')
        raw=stream.read(maximum+1)
    if len(raw)>maximum:raise Fault('INPUT_LIMIT','Input text exceeds its byte limit')
    return raw.decode('utf-8','strict')


def natural(args):
    if args.input:
        text=sys.stdin.read(262145) if args.input=='-' else bounded_text(args.input)
        if len(text.encode())>262144:raise Fault('INPUT_LIMIT','Request file exceeds the byte limit')
        value=json.loads(text)
        if value.get('model')!=args.model:raise Fault('PROFILE_MISMATCH','Request-file model differs from command model')
        return value,Path.cwd() if args.input=='-' else Path(args.input).resolve().parent
    if args.command=='infer':raise Fault('PROTOCOL_ERROR','infer requires --input')
    xs=[]
    text=args.text
    if args.text_file:
        if text is not None:raise Fault('PROTOCOL_ERROR','Choose --text or --text-file')
        text=bounded_text(args.text_file,65536)
    if text is not None:xs.append({'type':'text','text':text})
    xs += [{'type':'image','path':path} for path in args.image]
    if args.audio:xs.append({'type':'audio','path':args.audio})
    if args.video:xs.append({'type':'video','path':args.video,'use':'audio' if args.command=='transcribe' else 'visual'})
    task={'embed':'embedding','score':'scoring','transcribe':'transcription','generate':'generation'}[args.command]
    value={'schema_version':1,'model':args.model,'task':task,'schedule':({'device':args.device} if args.device else {}),'timeout_ms':int(args.timeout*1000)}
    if args.cpu_graph_fallback:value['schedule']['cpu_graph_fallback']=args.cpu_graph_fallback
    if args.pin:value['pin_id']=args.pin
    if task=='generation':
        value.update(input={'messages':[{'role':'user','parts':xs}]},options={'temperature':args.temperature})
        if args.max_new_tokens is not None:
            value['options']['max_new_tokens'] = args.max_new_tokens
    elif task=='scoring':
        value['input']={'query':{'parts':xs},'candidates':[{'parts':[{'type':'text','text':s}]} for s in args.candidate]}
    else:
        value['input']={'items':[{'parts':xs}]}
        value['options']={'purpose':args.purpose} if task=='embedding' else {}
        if task=='transcription':
            if args.language:value['options']['language']=args.language
            if args.timestamps:value['options']['timestamps']=True
    return value,Path.cwd()


def output(value,args):
    if args.json or not sys.stdout.isatty():print(json.dumps(value,ensure_ascii=False,separators=(',',':')))
    elif isinstance(value,dict) and 'text' in value:print(value['text'])
    else:print(json.dumps(value,ensure_ascii=False,indent=2))


def infer_value(client,value,base,args):
    from .validation import request as validate_request, parts, tensor_input
    is_tensor = tensor_input(value, local=True)
    if not is_tensor:
        if 'task' not in value:
            value['task'] = client.call('models.describe', {'model': value['model']})['task']
        value.setdefault('schema_version', 1)
        validate_request(value, local=True)
    deadline=time.monotonic()+args.timeout;uploaded={};job=None
    try:
        if is_tensor:
            tensors = value.get('input')
            if not isinstance(tensors, dict) or not 1 <= len(tensors) <= 16:
                raise Fault('PROTOCOL_ERROR', 'Expected a map of named tensors')
            for tensor in tensors.values():
                if not isinstance(tensor, dict) or ('path' in tensor and (
                        set(tensor) != {'dtype', 'shape', 'path'} or not isinstance(tensor['path'], str))):
                    raise Fault('PROTOCOL_ERROR', 'Invalid local tensor input')
            input_parts = tensors.values()
        else:
            input_parts = parts(value)
        for part in input_parts:
            if 'path' in part:
                path=str((base/part['path']).absolute())
                if path not in uploaded:uploaded[path]=client.upload(path,timeout=max(.001,deadline-time.monotonic()))
                part['blob_id']=uploaded[path];part.pop('path')
        value['timeout_ms']=min(value.get('timeout_ms',int(args.timeout*1000)),max(1,int((deadline-time.monotonic())*1000)))
        if not is_tensor:
            validate_request(value)
        job=client.call('infer.submit',{'request':value,'idempotency_key':secrets.token_hex(16)})
        return job if args.detach else client.wait(job['job_id'],timeout=max(.001,deadline-time.monotonic()))
    except KeyboardInterrupt:
        if job:
            with contextlib.suppress(Exception):client.call('job.cancel',{'job_id':job['job_id']})
            print(json.dumps({'code':'CANCELLED','job_id':job['job_id'],'cancellation_pending':True}),file=sys.stderr)
        raise Fault('CANCELLED','Terminal request cancelled') from None
    finally:
        for token in uploaded.values():
            with contextlib.suppress(Exception):client.call('input.release',{'blob_id':token})


def main(argv=None):
    args=parser().parse_args(argv)
    try:
        if args.command=='serve':
            from .service import serve
            asyncio.run(serve(args.config));return 0
        control=args.command in ('add','resume','update') or args.command in ('wait','cancel','jobs') and args.registration
        with API(args.socket,control=control) as client:
            command=args.command
            if command=='models':result=client.call('models.list')
            elif command=='formats':result=client.call('formats.list')
            elif command=='status':result=client.call('status')
            elif command=='inspect':result=client.call('models.describe',{'model':args.model,'resolved':args.resolved})
            elif command=='load':
                schedule={'device':args.device} if args.device else {}
                if args.cpu_graph_fallback:schedule['cpu_graph_fallback']=args.cpu_graph_fallback
                job=client.call('residency.acquire',{'model':args.model,'schedule':schedule,'ttl_seconds':args.ttl,'idempotency_key':secrets.token_hex(16)})
                result=job if args.detach else client.wait(job['job_id'],timeout=args.timeout)
            elif command=='unload':
                if args.pin:pins=[{'pin_id':args.pin}]
                elif args.model:pins=client.call('residency.list',{'model':args.model})['pins']
                else:raise Fault('PROTOCOL_ERROR','unload requires a model or --pin')
                result={'released':[client.call('residency.release',{'pin_id':p['pin_id']}) for p in pins]}
            elif command=='add':
                if args.recipe:
                    recipe=json.loads(bounded_text(args.recipe))
                    if args.source:raise Fault('PROTOCOL_ERROR','Use a source or --recipe')
                else:
                    if not args.source:raise Fault('PROTOCOL_ERROR','add requires a Hugging Face repository')
                    source={'repository':args.source}
                    if args.revision:source['revision']=args.revision
                    recipe={'schema_version':1,'name':args.name or args.source.split('/')[-1].lower(),'source':source}
                job=client.call('registration.submit',{'recipe':recipe,'idempotency_key':secrets.token_hex(16),'noninteractive':args.non_interactive})
                result=job if args.detach else client.wait(job['job_id'],timeout=args.timeout,registration=True)
            elif command=='update':
                if args.proposal:
                    if not args.activate or args.expected_generation is None or args.revision or args.overlay:raise Fault('PROTOCOL_ERROR','Existing proposal activation requires --activate and --expected-generation')
                    result={'proposal_id':args.proposal,'catalogue_generation':args.expected_generation}
                else:
                    if not args.revision:raise Fault('PROTOCOL_ERROR','Update preparation requires --revision')
                    params={'name':args.name,'revision':args.revision,'idempotency_key':secrets.token_hex(16)}
                    if args.overlay:params['overlay']=json.loads(bounded_text(args.overlay))
                    job=client.call('models.update.prepare',params)
                    result=client.wait(job['job_id'],timeout=args.timeout,registration=True)
                if args.activate:
                    result=client.call('models.update.activate',{'proposal_id':result['proposal_id'],'expected_catalogue_generation':result['catalogue_generation'],'idempotency_key':secrets.token_hex(16)})
            elif command=='jobs':result=client.call('registration.list' if args.registration else 'job.list')
            elif command=='resume':
                changes={}
                for field in args.set:
                    key,separator,value=field.partition('=')
                    if not separator:raise Fault('PROTOCOL_ERROR','--set requires FIELD=VALUE')
                    try:changes[key]=json.loads(value)
                    except ValueError:changes[key]=value
                job=client.call('registration.resume',{'job_id':args.job,'set':changes})
                result=job if args.detach else client.wait(job['job_id'],timeout=args.timeout,registration=True)
            elif command=='wait':result=client.wait(args.job,timeout=args.timeout,registration=args.registration)
            elif command=='cancel':result=client.call(('registration' if args.registration else 'job')+'.cancel',{'job_id':args.job})
            else:
                if args.jsonl:
                    if not args.input:raise Fault('PROTOCOL_ERROR','--jsonl requires --input')
                    base=Path.cwd() if args.input=='-' else Path(args.input).absolute().parent
                    stream=sys.stdin.buffer if args.input=='-' else os.fdopen(os.open(args.input,os.O_RDONLY|os.O_NOFOLLOW),'rb')
                    status=0
                    try:
                        for index in range(128):
                            raw=stream.readline(262145)
                            if not raw:break
                            if len(raw)>262144:raise Fault('INPUT_LIMIT','JSONL record exceeds the byte limit')
                            try:
                                value=json.loads(raw)
                                if not isinstance(value,dict) or value.get('model')!=args.model:raise Fault('PROFILE_MISMATCH','JSONL record model differs from command')
                                result=infer_value(client,value,base,args)
                                print(json.dumps({'record':index+1,'ok':True,'data':result},ensure_ascii=False,allow_nan=False),flush=True)
                            except (Fault,ClientFault,ValueError) as error:
                                error=error if isinstance(error,(Fault,ClientFault)) else Fault('PROTOCOL_ERROR','Invalid JSONL record')
                                print(json.dumps({'record':index+1,'ok':False,'error':error.public()},ensure_ascii=False),flush=True);status=EXIT_CODES.get(error.code,7)
                        else:
                            if stream.read(1):raise Fault('INPUT_LIMIT','JSONL input exceeds 128 records')
                    finally:
                        if stream is not sys.stdin.buffer:stream.close()
                    return status
                value,base=natural(args)
                result=infer_value(client,value,base,args)
            output(result,args)
            return 0
    except (Fault,ClientFault) as error:
        print(json.dumps({'ok':False,'error':error.public()},ensure_ascii=False),file=sys.stderr)
        return EXIT_CODES.get(error.code,7)
    except (OSError,ValueError,KeyError) as error:
        code='SERVICE_UNAVAILABLE' if isinstance(error,(ConnectionError,FileNotFoundError)) else 'PROTOCOL_ERROR'
        print(json.dumps({'ok':False,'error':{'code':code,'message':str(error)[:256]}}),file=sys.stderr)
        return EXIT_CODES.get(code,2)


if __name__=='__main__':
    import contextlib
    raise SystemExit(main())

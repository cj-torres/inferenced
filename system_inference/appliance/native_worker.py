"""Private streaming input receiver and offline multimodal ONNX worker."""
from __future__ import annotations
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import queue
import resource
import shutil
import sys
import tempfile
import threading
import time
from ..worker import read_frame,write_frame,error_response
from ..protocol import Fault
from ..registry import RegistryError
from .execution import check_model,check_execution
from .media import Context
from .pipelines import create


def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--record',required=True)
    args=parser.parse_args(argv)
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    try:
        record=json.loads(Path(args.record).read_text())
        model,execution=record['model'],record['execution']
        check_model(model);check_execution(model,execution)
        pipeline=create(model,execution)
        write_frame({'type':'ready','model_id':model['model_id'],'execution_id':execution['execution_id']})
    except Exception as error:
        write_frame({'type':'failed',**error_response(None,error)})
        return 1
    pending=queue.Queue(maxsize=1)
    lock=threading.Lock()
    active={}
    def reader():
        try:
            while True:
                message=read_frame(sys.stdin.buffer)
                if message is None:pending.put(None);return
                if set(message)=={'cancel'}:
                    with lock:
                        current=active.get(message['cancel'])
                        if current:current['cancelled'].set();pipeline.cancel()
                    continue
                if set(message)=={'id','begin','timeout_ms'}:
                    if active:raise Fault('PROTOCOL_ERROR','Worker already has a request')
                    folder=Path(tempfile.mkdtemp(prefix='natural-'))
                    state={'directory':folder,'blobs':{},'cancelled':threading.Event(),'deadline':time.monotonic()+message['timeout_ms']/1000}
                    with lock:active[message['id']]=state
                    for token,info in message['begin'].items():
                        if not token.startswith('b_') or not token[2:].replace('_','').replace('-','').isalnum() or not 0<info['size']<=64*1024**2:
                            raise Fault('PROTOCOL_ERROR','Invalid worker input declaration')
                        path=folder/token
                        path.touch(mode=0o600,exist_ok=False)
                        state['blobs'][token]={'path':path,'size':info['size'],'sha256':info['sha256'],'offset':0,'hash':hashlib.sha256()}
                    if sum(b['size'] for b in state['blobs'].values())>256*1024**2:raise Fault('INPUT_LIMIT','Worker encoded input limit')
                elif set(message)=={'id','blob_id','offset','data_base64'}:
                    state=active[message['id']];blob=state['blobs'][message['blob_id']]
                    data=base64.b64decode(message['data_base64'],validate=True)
                    if not 0<len(data)<=131072 or message['offset']!=blob['offset'] or blob['offset']+len(data)>blob['size']:
                        raise Fault('PROTOCOL_ERROR','Worker input stream size mismatch')
                    with blob['path'].open('ab') as stream:stream.write(data)
                    blob['hash'].update(data);blob['offset']+=len(data)
                elif set(message)=={'id','request'}:
                    state=active[message['id']]
                    for blob in state['blobs'].values():
                        if blob['offset']!=blob['size'] or blob['hash'].hexdigest()!=blob['sha256']:raise Fault('PROFILE_MISMATCH','Worker input integrity mismatch')
                        blob['path'].chmod(0o400)
                    pending.put(message)
                else:raise Fault('PROTOCOL_ERROR','Invalid worker message')
        except Exception as error:
            pipeline.cancel();pending.put(error)
    threading.Thread(target=reader,daemon=True).start()
    while True:
        message=pending.get()
        if message is None:return 0
        if isinstance(message,Exception):write_frame(error_response(None,message));return 1
        state=active[message['id']]
        try:
            context=Context(state['deadline'],state['cancelled'].is_set)
            result=pipeline.infer(message['request'],{k:b['path'] for k,b in state['blobs'].items()},context)
            context.check()
            reply={'id':message['id'],'ok':True,'data':result}
        except Exception as error:
            if state['cancelled'].is_set():error=Fault('CANCELLED','Runtime cancellation completed')
            reply=error_response(message['id'],error)
        finally:
            shutil.rmtree(state['directory'])
            with lock:active.pop(message['id'],None)
        # A bounded array of JSON numbers can still exceed the encoded frame
        # limit. Report the failure without losing the resident sessions.
        try:
            write_frame(reply)
        except RegistryError as error:
            if error.code != 'RESOURCE_EXHAUSTED':
                raise
            write_frame(error_response(message['id'], error))


if __name__=='__main__':raise SystemExit(main())

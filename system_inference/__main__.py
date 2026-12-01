"""Explicit operator/diagnostic entry points; no shell or arbitrary model loader."""
import argparse
import asyncio
import json
import resource
from .config import load_config
from .protocol import Fault

def main(argv=None):
    parser=argparse.ArgumentParser(prog='system-inference')
    sub=parser.add_subparsers(dest='command',required=True)
    for command in ('serve','validate'):
        s=sub.add_parser(command);s.add_argument('--config',required=True)
    s=sub.add_parser('status');s.add_argument('--socket',default='/run/system-inference/inference.sock')
    args=parser.parse_args(argv)
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    try:
        if args.command=='status':
            from .client import Client
            with Client(socket_path=args.socket) as client:print(json.dumps(client.request('get_status',{},timeout_ms=5000),indent=2))
            return
        config=load_config(args.config)
        from .registry import Registry
        registry=Registry(config['registry_path'],production=config['production'])
        for rule in config['identities'].values():
            for profile in rule['profiles']:registry.get(profile)
        for profile in config['warm_profiles']:registry.get(profile)
        if args.command=='validate':
            print(json.dumps({'ok':True,'registry_revision':registry.revision,'approved_profiles':len(registry.profiles),'production':config['production']}));return
        from .server import serve
        asyncio.run(serve(config))
    except (Fault,ValueError,OSError) as e:
        parser.exit(1,json.dumps({'ok':False,'code':getattr(e,'code','CONFIGURATION_ERROR'),'message':getattr(e,'message','Configuration or runtime unavailable')})+'\n')

if __name__=='__main__':main()

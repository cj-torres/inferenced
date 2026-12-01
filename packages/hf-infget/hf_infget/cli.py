"""Hugging Face byte acquisition and generic daemon-call orchestration."""
import argparse,hashlib,json,os,secrets,sys,time
import tempfile
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path
from inference_client import API,Fault
from inference_client.packages import Packages, default_recipe_root
from inference_client.codec import canonical
from .runtime_install import ensure_recipe


def catalog():
    return json.loads(files('hf_infget').joinpath('catalog.json').read_text(encoding='utf-8'))


def catalog_entry(entries, selector):
    # Each shortcut and registered name selects one task. For a repository with
    # several tasks the first entry is the catalog's default.
    return next((row for row in entries if selector == row['name'] or selector in row['aliases']),
                None) or next((row for row in entries if selector == row['repository']), None)


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    fd, temporary = tempfile.mkstemp(prefix=path.stem + '.', dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(canonical(value));f.flush();os.fsync(f.fileno())
        os.replace(temporary,path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def resolve(repository,revision):
    from huggingface_hub import HfApi
    import re
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*',repository):raise Fault('PROTOCOL_ERROR','Expected HF publisher/repository')
    info=HfApi().model_info(repository,revision=revision,files_metadata=True)
    if not re.fullmatch('[0-9a-f]{40}',info.sha):raise Fault('SOURCE_CHANGED','HF did not return an immutable commit')
    if revision and re.fullmatch('[0-9a-f]{40}', revision) and info.sha != revision:
        raise Fault('SOURCE_CHANGED', 'Hugging Face returned a different commit than the requested pin')
    files=[]
    for f in info.siblings:
        if type(f.size)is not int or f.size<0:raise Fault('SOURCE_CHANGED','HF inventory lacks a concrete file size')
        row={'file_id':'f_'+hashlib.sha256(f.rfilename.encode()).hexdigest()[:40],'source_key':'main','path':f.rfilename,'encoded_bytes':f.size}
        if f.lfs and f.lfs.sha256:row['upstream_sha256']=f.lfs.sha256
        files.append(row)
    return {'sources':[{'source_key':'main','origin':{'provider':'huggingface','reference':repository,'revision':info.sha,**({'requested_revision':revision} if revision else {})}}],'files':files}


def parser():
    p=argparse.ArgumentParser(prog='hf-infget',description='Download HF assets selected by inferenced, then prepare/register through its API')
    p.add_argument('--socket');p.add_argument('--state-dir');p.add_argument('--cache-dir');p.add_argument('--json',action='store_true')
    sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('catalog', help='List packaged model IDs and ONNX recipes, offline')
    recipe = sub.add_parser('build-recipe', help='Construct a qualified text-input recipe from pinned source metadata')
    recipe.add_argument('model', help='Catalog model name, alias, or repository ID')
    recipe.add_argument('--source-dir', type=Path, help='Use a local snapshot directory instead of the Hub cache')
    draft = sub.add_parser('draft-embedding', help='Generate reviewable profile data for the shared managed text worker')
    draft.add_argument('repository')
    draft.add_argument('--revision', required=True)
    draft.add_argument('--name', required=True)
    draft.add_argument('--prompts', choices=['plain', 'bge-retrieval', 'e5-retrieval'], required=True)
    draft.add_argument('--normalize-output', action='store_true')
    builds = sub.add_parser('builds', help='Inspect pinned ONNX build paths and blockers for the top-100 snapshot')
    builds.add_argument('model', nargs='?', help='Snapshot rank or full repository ID')
    build = sub.add_parser('build-onnx', help='Build ONNX graphs in a new directory with a separate offline worker')
    build.add_argument('model', help='Snapshot rank or full repository ID')
    build.add_argument('--output', required=True)
    build.add_argument('--python', required=True, help='Python in the dedicated ONNX build venv')
    top = sub.add_parser('top', help='Rank public Hub models by 30-day downloads and check their catalog coverage')
    top.add_argument('--limit', type=int, default=10, metavar='K', help='Number of model repositories (default 10)')
    survey = sub.add_parser('survey', help='Screen ranked Hub models for reusable ONNX build paths')
    survey.add_argument('--limit', type=int, default=1000)
    survey.add_argument('--onnx-tag', action='store_true', help='Rank the Hub ONNX-library index')
    qualify = sub.add_parser('qualify-onnx', help='Build and test a pinned model through a reusable ONNX recipe')
    qualify.add_argument('model', help='Hub repository, or rank in a supplied survey')
    qualify.add_argument('--survey', type=Path)
    qualify.add_argument('--revision', help='Full commit SHA (required without a survey)')
    method = qualify.add_mutually_exclusive_group()
    method.add_argument('--route', choices=['auto', 'native', 'published'], default='auto')
    method.add_argument('--graph', help='Path to a specific published ONNX graph')
    qualify.add_argument('--output', required=True, type=Path)
    qualify.add_argument('--python', required=True, help='Python in a dedicated offline ONNX build environment')
    qualify.add_argument('--max-download-mib', type=int, default=1024)
    batch = sub.add_parser('qualify-batch', help='Build reusable survey candidates in rank order')
    batch.add_argument('--survey', required=True, type=Path)
    batch.add_argument('--output', required=True, type=Path)
    batch.add_argument('--python', required=True)
    batch.add_argument('--route', choices=['auto', 'native', 'published'], default='auto')
    batch.add_argument('--after', type=int, default=0)
    batch.add_argument('--limit', type=int, default=32)
    batch.add_argument('--workers', type=int, default=1)
    batch.add_argument('--max-download-mib', type=int, default=1024)
    encode = sub.add_parser('encode-text', help='Build a daemon tensor request from a tested forward recipe')
    encode.add_argument('artifact', type=Path)
    encode.add_argument('--model', required=True)
    encode.add_argument('--text', required=True)
    encode.add_argument('--pair')
    install = sub.add_parser('install', help='Prepare and register a pinned catalog model')
    install.add_argument('repository', metavar='MODEL', help='Catalog alias or full Hugging Face repository ID')
    install.add_argument('--timeout', type=float, default=7200)
    for name in ('import','plan'):
        q=sub.add_parser(name);q.add_argument('repository');q.add_argument('--revision');q.add_argument('--name');q.add_argument('--task');q.add_argument('--target',action='append',choices=['cpu','gpu','npu']);q.add_argument('--require-all-targets',action='store_true');q.add_argument('--non-interactive',action='store_true');q.add_argument('--prepare-only',action='store_true');q.add_argument('--detach',action='store_true');q.add_argument('--timeout',type=float,default=7200)
    for name in ('resume','status','cancel'):
        q=sub.add_parser(name);q.add_argument('import_id');q.add_argument('--timeout',type=float,default=7200)
        if name=='resume':q.add_argument('--task');q.add_argument('--non-interactive',action='store_true')
    for name in ('install', 'resume'):
        command = sub.choices[name]
        command.add_argument('--wheelhouse', type=Path, help='Local directory containing trusted release wheels')
        command.add_argument('--recipe-root', type=Path, help="Operator-configured recipe directory for this daemon")
    return p


def provision_catalog_recipe(args, journal, progress):
    pack = journal['pack']
    socket = args.socket or journal.get('socket')
    with API(socket, control=True) as api:
        preparation = api.call('status').get('preparation', {})
        managed = preparation.get('recipe_packs', {})
        if managed.get('version') != version('hf-infget'):
            raise Fault('UNSUPPORTED_CAPABILITY', 'Catalog installation needs the matching inferenced release with managed recipe support.')
        root = Path(journal['recipe_root'])
        if str(root) != managed.get('root'):
            raise Fault('NEEDS_INPUT', 'Recipe directories differ. Set --recipe-root to the local directory configured by the service operator.')
        if not set(journal['targets']).issubset(preparation.get('default_targets', [])):
            raise Fault('BACKEND_UNAVAILABLE', 'The requested catalog target is unavailable on this service')
        if pack in managed['installed']:
            return
        rows = api.call('recipes.list')['recipes']
        if not any(row['recipe'] == journal['recipe_id'] and journal['task'] in row['tasks'] for row in rows):
            raise Fault('NEEDS_ADAPTER', 'The selected recipe and task are unavailable in this release')
    # Installing a runtime may take minutes. Keep the daemon connection free during pip and network I/O.
    progress({'stage': 'INSTALL_RECIPE', 'pack': pack})
    wheelhouse = journal.get('wheelhouse')
    ensure_recipe(pack, root, Path(wheelhouse) if wheelhouse else None)
    with API(socket, control=True) as api:
        managed = api.call('status').get('preparation', {}).get('recipe_packs', {})
        if pack not in managed.get('installed', []):
            raise Fault('NEEDS_ADAPTER', 'The daemon could not open the installed recipe. Check the configured recipe directory and its ownership.')


def run(args,journal,path):
    def finish_registration(api):
        if journal.get('recipe_id') and not journal.get('source_released'):
            api.call('sources.release', {'source_set_id':journal['source_set_id'], 'idempotency_key':journal['key']+'.source-release'})
            journal['source_released'] = True
            save(path,journal)
        return journal['registration'] | {'import_id':journal['import_id']}

    def progress(value):
        if value.get('stage')=='TRANSFER':
            now=time.monotonic()
            if now-progress.last<1 and value['completed_bytes']!=value['total_bytes']:return
            progress.last=now
        print(json.dumps({'import_id':journal['import_id'],**value}),file=sys.stderr,flush=True)
    progress.last=0
    if (args.command in ('install', 'resume') and journal.get('pack')
            and not any(journal.get(k) for k in ('cancelled', 'registration', 'prepared'))):
        provision_catalog_recipe(args, journal, progress)
    with API(args.socket or journal.get('socket'),control=True) as api:
        packages=Packages(api)
        if args.command=='cancel':
            if journal.get('registration'):return {'state':'REGISTERED','registration':journal['registration'],'cancelled':False}
            if journal.get('job_id'):
                result=api.call('preparation.cancel',{'job_id':journal['job_id'],'idempotency_key':journal['key']+'.cancel'})
            else:result={'state':'CANCELLED','download_active':False}
            journal['cancelled']=True;save(path,journal);return result
        if args.command=='status':
            return {'import_id':journal['import_id'],'registration':journal.get('registration'),'prepared':journal.get('prepared'),**({'job':api.call('preparation.get',{'job_id':journal['job_id']})} if journal.get('job_id') else {})}
        if journal.get('registration'):return finish_registration(api)
        if journal.get('cancelled'):raise Fault('CANCELLED','This import was cancelled')
        if journal.get('recipe_id') and not journal.get('pack') and not journal.get('prepared') and not journal.get('build_job'):
            preparation = api.call('status').get('preparation', {})
            if not preparation.get('reference_worker_configured'):
                raise Fault('NEEDS_EXPORT', 'Configure an offline reference_runtime before installing a source-export model. See docs/catalog.md.')
            if not set(journal['targets']).issubset(preparation.get('default_targets', [])):
                raise Fault('BACKEND_UNAVAILABLE', 'The requested catalog target is unavailable on this service')
            recipes = api.call('recipes.list')['recipes']
            if not any(r['recipe'] == journal['recipe_id'] and journal['task'] in r['tasks'] for r in recipes):
                raise Fault('NEEDS_ADAPTER', 'The requested ONNX recipe and task are unavailable on this service')
        if args.command == 'resume' and journal.get('job_id') and not journal.get('prepared'):
            job = api.call('preparation.get', {'job_id': journal['job_id']})
            if job['state'] == 'FAILED':
                # The daemon retries this owned job in a fresh staging directory.
                # Deriving the key from the attempt also tolerates a lost reply.
                retry_key = f"{journal['key']}.{journal['job_id']}.{job.get('attempt', 0)}"
                api.call('preparation.resume', {'job_id':journal['job_id'], 'idempotency_key':retry_key})
        if not journal.get('inventory'):
            progress({'stage':'RESOLVE_HF'});journal['inventory']=resolve(journal['repository'],journal.get('revision'));save(path,journal)
        inventory=journal['inventory'];key=journal['key']
        if not journal.get('source_set_id'):
            journal['source_set_id']=packages.source(inventory['sources'],inventory['files'],key);save(path,journal)
        if not journal.get('prepared') and not journal.get('build_job'):
            targets=journal.get('targets') or packages.default_targets()
            for round_ in range(journal.get('round',0),16):
                request={'schema_version':1,'source_set_id':journal['source_set_id'],'targets':targets,'require_all_targets':journal.get('require_all_targets',False),'timeout_ms':journal.get('timeout_ms',int(args.timeout*1000))}
                if journal.get('task'):request['task']=journal['task']
                if journal.get('recipe_id'):request['recipe_id']=journal['recipe_id']
                progress({'stage':'PLAN','round':round_})
                d=api.call('packages.plan',{'request':request,'idempotency_key':key+'.plan.'+str(round_)})
                journal.update(job_id=d['job_id'],round=round_);save(path,journal)
                plan=packages.wait(d['job_id'],timeout=args.timeout,progress=progress)
                if plan['status']=='NEEDS_INPUT':
                    journal['needs_input']=plan;save(path,journal)
                    if not journal.get('non_interactive') and sys.stdin.isatty() and set(plan['required_fields'])=={'task'}:
                        options=plan['required_fields']['task']['enum'];print('Choose task ('+', '.join(options)+'): ',file=sys.stderr,end='',flush=True);choice=input().strip()
                        if choice not in options:raise Fault('NEEDS_INPUT','Select one of the required task values')
                        journal['task']=choice;journal['round']=round_+1;save(path,journal);continue
                    raise Fault('NEEDS_INPUT','Daemon needs fields '+','.join(plan['required_fields'])+'; resume with --task or inspect the import journal')
                if plan['status']=='READY':
                    if journal.get('recipe_id') and (plan.get('recipe'), plan.get('task')) != (journal['recipe_id'], journal['task']):
                        raise Fault('PLAN_CHANGED', 'The selected plan does not match the catalog recipe and task')
                    if journal.get('pack'):
                        entry = catalog_entry(catalog(), journal['name'])
                        if entry and entry.get('input_family') and entry['revision'] == journal['revision']:
                            from .input_recipe import check_install_plan
                            check_install_plan(entry, plan, args.cache_dir or journal.get('cache_dir'))
                    journal['plan_id']=plan['plan_id'];save(path,journal);break
                if journal.get('plan_only') and any('reference-network' in f['roles'] for f in plan.get('required_assets',[])):
                    return {'import_id':journal['import_id'],'plan':plan,'weights_downloaded':False}
                from huggingface_hub import hf_hub_download
                origin=inventory['sources'][0]['origin']
                requested=plan.get('required_assets',[])
                if not requested:raise Fault('PLAN_STALLED','Daemon returned no remaining asset requirement')
                byid={f['file_id']:f for f in inventory['files']}
                for wanted in requested:
                    entry=byid.get(wanted['file_id'])
                    if entry is None or any(entry[k]!=wanted[k] for k in ('path','encoded_bytes','source_key')):raise Fault('PROTOCOL_ERROR','Daemon requested an asset outside the pinned inventory')
                    state=packages.file_state(journal['source_set_id'],entry['file_id'])
                    if state.get('state')=='VERIFIED':continue
                    progress({'stage':'DOWNLOAD','path':entry['path']})
                    local=hf_hub_download(origin['reference'],entry['path'],revision=origin['revision'],cache_dir=args.cache_dir or journal.get('cache_dir'))
                    packages.upload(journal['source_set_id'],entry,local,key+'.'+entry['file_id'],progress)
                journal['round']=round_+1;save(path,journal)
            else:raise Fault('PLAN_STALLED','Planning exceeded 16 rounds')
            if journal.get('plan_only'):return {'import_id':journal['import_id'],'plan_id':journal['plan_id']}
            d=api.call('packages.prepare',{'plan_id':journal['plan_id'],'idempotency_key':key+'.prepare'})
            journal.update(build_job=d['job_id'],job_id=d['job_id']);save(path,journal)
        if journal.get('detach') and args.command!='resume':return {'import_id':journal['import_id'],'job_id':journal['build_job'],'state':'PREPARING','resume_to_register':True}
        if not journal.get('prepared'):
            journal['prepared']=packages.wait(journal['build_job'],timeout=args.timeout,progress=progress);save(path,journal)
        if journal.get('prepare_only'):return journal['prepared']|{'import_id':journal['import_id']}
        result=api.call('registration.commit',{'prepared_id':journal['prepared']['prepared_id'],'name':journal['name'],'name_defaults':{},'expected_name_binding':None,'idempotency_key':key+'.register'},timeout_ms=30000)
        journal['registration']=result;save(path,journal);return finish_registration(api)


def main(argv=None):
    args=parser().parse_args(argv);root=Path(args.state_dir or os.environ.get('XDG_STATE_HOME',str(Path.home()/'.local/state')))/'hf-infget'
    try:
        if args.command == 'build-recipe':
            from .input_recipe import build_input_recipe
            entry = catalog_entry(catalog(), args.model)
            result = build_input_recipe(entry, source_dir=args.source_dir, cache_dir=args.cache_dir)
            print(json.dumps(result, indent=2))
            return 0
        if args.command == 'draft-embedding':
            from .embedding_draft import draft
            value = draft(args.repository, args.revision, args.name, prompts=args.prompts,
                          normalize=args.normalize_output, cache_dir=args.cache_dir)
            print(json.dumps(value, indent=2))
            return 0
        if args.command in ('builds', 'build-onnx'):
            from collections import Counter
            from .builds import build, describe, select_model, snapshot
            data = snapshot()
            if args.command == 'build-onnx':
                result = build(select_model(data['models'], args.model), args.output, args.python, args.cache_dir)
            else:
                rows = [select_model(data['models'], args.model)] if args.model else data['models']
                entries = catalog()
                models = [describe(row, entries) for row in rows]
                result = {**data, 'coverage_counts': dict(Counter(model['coverage'] for model in models)), 'models': models}
            print(json.dumps(result, indent=2))
            return 0
        if args.command == 'survey':
            from .coverage import survey
            print(json.dumps(survey(args.limit, catalog(), onnx_tag=args.onnx_tag), separators=(',', ':')))
            return 0
        if args.command == 'qualify-onnx':
            from .builds import build
            from .coverage import plan_model, surveyed_model
            if not 1 <= args.max_download_mib <= 8192:
                raise Fault('INPUT_LIMIT', '--max-download-mib must be between 1 and 8192')
            repository, revision = args.model, args.revision
            if args.survey:
                if revision:
                    raise Fault('PROTOCOL_ERROR', 'Choose a survey pin or --revision')
                selected = surveyed_model(args.survey, args.model)
                repository, revision = selected['repository'], selected['revision']
            row = plan_model(repository, revision, route=args.route, graph=args.graph,
                             max_bytes=args.max_download_mib * 1024**2)
            result = build(row, args.output, args.python, args.cache_dir)
            print(json.dumps(result, indent=2))
            return 0
        if args.command == 'qualify-batch':
            from .coverage_batch import build_batch
            if (not 0 <= args.after <= 10000 or not 1 <= args.limit <= 10000 or not 1 <= args.workers <= 4
                    or not 1 <= args.max_download_mib <= 8192):
                raise Fault('INPUT_LIMIT', 'Invalid survey range, worker count, or per-model download limit')
            result = build_batch(args.survey, args.output, args.python, route=args.route, after=args.after,
                                 count=args.limit, workers=args.workers, max_bytes=args.max_download_mib * 1024**2,
                                 cache_dir=args.cache_dir)
            print(json.dumps(result, indent=2))
            return 0
        if args.command == 'encode-text':
            from .forward_input import text_request
            print(json.dumps(text_request(args.artifact, args.model, args.text, args.pair), ensure_ascii=False))
            return 0
        if args.command == 'top':
            from .top import top_models
            print(json.dumps(top_models(args.limit, catalog()), indent=2))
            return 0
        if args.command == 'catalog':
            print(json.dumps({'models': catalog()}, indent=2))
            return 0
        if args.command in ('import','plan','install'):
            if not 0<args.timeout<=86400:raise Fault('PROTOCOL_ERROR','Timeout must be positive and at most 24 hours')
            if args.command == 'install':
                entry = catalog_entry(catalog(), args.repository)
                if entry is None:
                    raise Fault('NEEDS_ADAPTER', 'Unknown catalog model ID. Run hf-infget catalog to list supported IDs.')
            token='import_'+secrets.token_hex(16);path=root/(token+'.json')
            journal = {'import_id':token, 'key':secrets.token_hex(16), 'socket':args.socket,
                       'repository':args.repository, 'cache_dir':args.cache_dir, 'timeout_ms':int(args.timeout*1000)}
            if args.command == 'install':
                wheelhouse = args.wheelhouse or os.environ.get('INFERENCED_WHEELHOUSE')
                journal.update({k:entry[k] for k in ('repository', 'revision', 'name', 'task', 'recipe_id', 'pack')},
                               recipe_root=str((args.recipe_root or default_recipe_root(version('hf-infget'))).expanduser().absolute()),
                               wheelhouse=str(Path(wheelhouse).expanduser().absolute()) if wheelhouse else None,
                               targets=[entry['target']], require_all_targets=True, non_interactive=True)
            else:
                journal.update(revision=args.revision, name=args.name or args.repository.split('/')[-1].lower(),
                               task=args.task, targets=args.target, require_all_targets=args.require_all_targets,
                               non_interactive=args.non_interactive, prepare_only=args.prepare_only,
                               detach=args.detach, plan_only=args.command=='plan')
            save(path,journal)
        else:
            import re
            if not re.fullmatch(r'import_[0-9a-f]{32}',args.import_id):raise Fault('PROTOCOL_ERROR','Invalid import ID')
            path=root/(args.import_id+'.json');journal=json.loads(path.read_text())
            if args.command == 'resume' and (args.wheelhouse or args.recipe_root):
                if not journal.get('pack'):
                    raise Fault('PROTOCOL_ERROR', 'Recipe setup options require a managed catalog import')
                if args.wheelhouse:
                    journal['wheelhouse'] = str(args.wheelhouse.expanduser().absolute())
                if args.recipe_root:
                    journal['recipe_root'] = str(args.recipe_root.expanduser().absolute())
                save(path,journal)
            if args.command=='resume' and args.task:
                if not journal.get('needs_input') or journal.get('build_job'):raise Fault('PROTOCOL_ERROR','Task can only answer a pending planning question')
                journal['task']=args.task;journal['round']=journal.get('round',0)+1;journal.pop('needs_input',None);save(path,journal)
            if args.command=='resume' and args.non_interactive:journal['non_interactive']=True
        try:result=run(args,journal,path)
        except KeyboardInterrupt:
            if journal.get('job_id'):
                try:
                    with API(args.socket or journal.get('socket'),control=True) as api:api.call('preparation.cancel',{'job_id':journal['job_id'],'idempotency_key':journal['key']+'.cancel'})
                except Exception:pass
            raise Fault('CANCELLED','Interrupted; inspect import '+journal['import_id']) from None
        print(json.dumps(result,ensure_ascii=False));return 0
    except Fault as error:
        print(json.dumps({'ok':False,'error':error.public(),**({'import_id':journal['import_id']} if 'journal' in locals() else {})}),file=sys.stderr);return {'NEEDS_INPUT':3,'NEEDS_ADAPTER':4,'NEEDS_EXPORT':4,'UNAUTHORIZED':5,'RESOURCE_EXHAUSTED':6,'CANCELLED':8}.get(error.code,7)
    except Exception as error:
        # HF exceptions can contain signed URLs: report type, not raw exception.
        print(json.dumps({'ok':False,'error':{'code':'IMPORT_FAILED','message':'Import failed: '+type(error).__name__,'retryable':True},**({'import_id':journal['import_id']} if 'journal' in locals() else {})}),file=sys.stderr);return 7
if __name__=='__main__':raise SystemExit(main())

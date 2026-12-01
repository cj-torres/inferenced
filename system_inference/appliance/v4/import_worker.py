"""Validate independently authored local packages against installed procedures."""
import argparse
from pathlib import Path
from .common import *
from .packages import runtime_model,manifest_for
from ..recipes import RECIPES
from .. import visual_models
from ..execution import check_model
from ..onnx_assets import validate as validate_onnx


def check_recipe_settings(folder, recipe, task, settings):
    """A procedure can serve several supported processor or decoding settings."""
    if recipe['version'] != '1':
        raise Fault('NEEDS_ADAPTER', 'Unsupported package procedure version')
    candidates = [(kind, spec) for kind, spec in RECIPES.items()
                  if spec['recipe'] == recipe['id'] and task in spec['tasks']]
    for kind, spec in candidates:
        expected = spec['settings']
        if kind == 'vit-imagenet':
            config = read(folder / 'config.json', 1024 * 1024)
            if visual_models.match(config) != kind:
                raise Fault('NEEDS_ADAPTER', 'ImageNet label settings use an unreviewed configuration')
            expected = {**expected, 'class_labels': visual_models.imagenet_labels(config)}
        if settings == expected:
            return
    raise Fault('NEEDS_ADAPTER', 'Package settings require a supported recipe variant')


def inspect(folder):
    folder=Path(folder);m=read(folder/'model.json',4*1024**2);validate(m,'model-manifest')
    if m['contract'].get('recipe') != m['recipe']['id'] or m['contract'].get('task') != m['task']:
        raise Fault('PROFILE_MISMATCH', 'Package task or recipe differs from its semantic contract')
    check_recipe_settings(folder, m['recipe'], m['task'], m['contract'].get('settings'))
    files=[{'path':f['path'],'size':f['encoded_bytes'],'sha256':f['sha256']} for f in m['files']]
    computed={'model_id':digest('natural-model-v1',m['contract']),'artifact_id':digest('natural-artifact-v1',files)}
    if m['task']=='embedding':computed['vector_space_id']=digest('natural-vector-space-v1',m['contract'])
    for key,value in computed.items():
        if key in m and m[key]!=value:raise Fault('INTEGRITY_MISMATCH','Supplied '+key+' disagrees with package contents')
        m[key]=value
    package_id=identity('inferenced-package-v1',{k:v for k,v in m.items() if k!='package_id'})
    if m.get('package_id',package_id)!=package_id:raise Fault('INTEGRITY_MISMATCH','Supplied package identity is invalid')
    m['package_id']=package_id
    paths={f['path'] for f in files}
    if len(paths)!=len(files):raise Fault('PROTOCOL_ERROR','Duplicate package payload path')
    if paths!={str(p.relative_to(folder)) for p in folder.rglob('*') if p.is_file() and p!=folder/'model.json'}:raise Fault('INTEGRITY_MISMATCH','Package contains missing or unlisted assets')
    if any(v['graph'] not in paths for v in m['networks'].values()):raise Fault('INTEGRITY_MISMATCH','Network role references an unlisted asset')
    for proc in m['processors'].values():
        if any(a not in paths for a in proc['assets']):raise Fault('INTEGRITY_MISMATCH','Processor references an unlisted asset')
    for p in folder.rglob('*'):
        if p.is_symlink():raise Fault('INTEGRITY_MISMATCH','Symbolic links are not package payloads')
    model=runtime_model(m,folder)
    if manifest_for(model)!=m:raise Fault('NEEDS_ADAPTER','Manifest processor/procedure fields differ from the installed recipe')
    check_model(model);validate_onnx(model)
    return model


def main():
    p=argparse.ArgumentParser();p.add_argument('--package',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    try:result={'model':inspect(a.package)}
    except Fault as error:result={'error':error.public()}
    atomic_json(a.output,result)
if __name__=='__main__':main()

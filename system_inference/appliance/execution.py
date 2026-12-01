"""Content and runtime identities for natural-input execution certificates."""
from pathlib import Path
import importlib.metadata
import importlib.util
import platform
from ..registry import digest, hash_file
from . import whisper_models
from . import florence, clap, ctc_asr, visual_models
from ..protocol import Fault


def implementation(recipe, *, evidence_directory=None):
    files = {}
    here = Path(__file__).parent
    for name in ('pipelines.py', 'media.py', 'execution.py', 'native_worker.py', 'recipe_modules.py', 'graph_contracts.py'):
        files['appliance/'+name] = hash_file(here/name)
    for name in ('backends.py','hardware.py','tensors.py'):
        files['broker/'+name] = hash_file(here.parent/name)
    versions = {}
    from .recipe_modules import pack_name
    pack = pack_name(recipe)
    wheel = 'inferenced-recipe-' + pack.replace('_', '-')
    package = wheel.replace('-', '_')
    # CPU and GPU wheels export the same module; attest the distribution that actually owns it.
    owners = importlib.metadata.packages_distributions().get('onnxruntime', [])
    providers = [name for name in ('onnxruntime', 'onnxruntime-gpu') if name in owners]
    if len(providers) != 1:
        raise Fault('BACKEND_UNAVAILABLE', 'Install exactly one ONNX Runtime distribution for this recipe')
    modules = [package, 'numpy', 'onnxruntime']
    distributions = [wheel, 'numpy', providers[0]]
    if pack != 'ctc_asr':
        modules.append('tokenizers')
        distributions.append('tokenizers')
    if pack not in ('text_embedding', 'masked_lm', 'causal_lm', 'clap', 'ctc_asr'):
        modules.append('PIL')
        distributions.append('Pillow')
    if recipe not in (florence.ID, 'siglip2-pillow.v1', *visual_models.IDS, *visual_models.IMAGE_IDS) and pack not in ('text_embedding', 'masked_lm', 'causal_lm', 'clap', 'ctc_asr'):
        modules += ['torch', 'transformers']
        distributions += ['torch', 'transformers']
    if recipe in ('siglip2.v1', 'qwen3vl.v1'):
        modules.append('torchvision')
        distributions.append('torchvision')
    if recipe == 'mdeberta-v3-base-generator-mask.v1':
        modules.append('sentencepiece')
        distributions.append('sentencepiece')
    if recipe in whisper_models.IDS:
        modules += ['scipy', 'soundfile', '_soundfile', '_cffi_backend']
        distributions += ['scipy', 'soundfile']
    for name in modules:
        spec = importlib.util.find_spec(name)
        if spec is None:raise Fault('BACKEND_UNAVAILABLE','Required processor runtime is absent')
        roots = list(spec.submodule_search_locations or [])
        if roots:
            for path in sorted(Path(roots[0]).rglob('*')):
                relative = path.relative_to(roots[0])
                qualification_fixture = name == package and relative.parts[0] == 'fixtures' and path.suffix in ('.wav', '.json')
                if path.is_file() and (path.suffix in ('.py', '.so') or '.so.' in path.name or qualification_fixture):
                    files[name + '/' + str(relative)] = hash_file(path)
        else:
            files[name] = hash_file(spec.origin)
    for name in distributions:
        dist = importlib.metadata.distribution(name)
        versions[name] = dist.version
        # Wheels can keep decoder and linear-algebra libraries beside the package.
        for entry in dist.files or ():
            if entry.parts and entry.parts[0].endswith('.libs') and '.so' in entry.name:
                files['wheel/' + str(entry)] = hash_file(dist.locate_file(entry))
    decoders = ('ffmpeg', 'ffprobe') if recipe in (*ctc_asr.IDS, clap.ID, 'qwen3vl.v1', *whisper_models.IDS) else ()
    for name in decoders:
        files['decoder/'+name] = hash_file('/usr/bin/'+name)
    include_cuda = 'onnxruntime-gpu' in distributions
    spec=importlib.util.find_spec('nvidia') if include_cuda else None
    for root in (spec.submodule_search_locations or []) if spec else []:
        for path in sorted(Path(root).rglob('*.so*')):
            if path.is_file():files['nvidia/'+str(path.relative_to(root))]=hash_file(path)
    for path in sorted(Path('/usr/lib/x86_64-linux-gnu').glob('libcuda.so.*')) if include_cuda else ():
        if path.is_file():files['driver/'+path.name]=hash_file(path)
    # Linker-resolved multimedia libraries affect decoding, even when the
    # front-end executable bytes remain unchanged.
    import subprocess
    for name in decoders:
        result = subprocess.run(['/usr/bin/ldd','/usr/bin/'+name],capture_output=True,text=True,timeout=5,check=True)
        for line in result.stdout.splitlines():
            fields=line.split()
            paths=[v for v in fields if v.startswith('/')]
            for value in paths:
                path=Path(value)
                if path.is_file():files['decoder-library/'+path.name]=hash_file(path)
    manifest={'versions':versions,'files':files,'architecture':platform.machine()}
    identity=digest('natural-runtime-build-v1',manifest)
    if evidence_directory is not None:
        from .catalogue import atomic_json
        atomic_json(Path(evidence_directory)/(identity.split(':')[1]+'.json'),manifest)
    return {'versions':versions,'manifest_id':identity,'file_count':len(files),'architecture':platform.machine()}


def check_model(model):
    root=Path(model['artifact_path'])
    if digest('natural-model-v1',model['contract'])!=model['model_id']:
        raise Fault('PROFILE_MISMATCH','Model semantic identity is invalid')
    expected=digest('natural-vector-space-v1',model['contract']) if model['task']=='embedding' else None
    if model.get('vector_space_id')!=expected:
        raise Fault('PROFILE_MISMATCH','Embedding space identity is invalid')
    manifest=model['artifact_manifest']
    if digest('natural-artifact-v1',manifest)!=model['artifact_id']:
        raise Fault('PROFILE_MISMATCH','Model artifact identity is invalid')
    for record in manifest:
        relative=Path(record['path'])
        if relative.is_absolute() or '..' in relative.parts:
            raise Fault('PROFILE_MISMATCH','Invalid model artifact path')
        path=root/relative
        if any(parent.is_symlink() for parent in (path,*path.parents)):
            raise Fault('PROFILE_MISMATCH','Artifact path contains a symbolic link')
        if not path.is_file() or path.is_symlink() or path.stat().st_size!=record['size'] or hash_file(path)!=record['sha256']:
            raise Fault('PROFILE_MISMATCH','Model artifact bytes changed')


def check_execution(model, execution):
    from ..hardware import discover
    if execution['model_id']!=model['model_id'] or execution['artifact_id']!=model['artifact_id']:
        raise Fault('PROFILE_MISMATCH','Execution belongs to different model artifacts')
    body={k:v for k,v in execution.items() if k!='execution_id'}
    if digest('natural-execution-v1',body)!=execution['execution_id']:
        raise Fault('PROFILE_MISMATCH','Execution identity is invalid')
    if execution['implementation']!=implementation(model['recipe']):
        raise Fault('NOT_CERTIFIED','Processor or runtime changed; recertification is required')
    matches=[d for d in discover() if d.id==execution['device']['id'] and d.accessible]
    if len(matches)!=1 or matches[0].driver!=execution['device']['driver'] or matches[0].model!=execution['device']['model']:
        raise Fault('NOT_CERTIFIED','Certified device is unavailable or changed')

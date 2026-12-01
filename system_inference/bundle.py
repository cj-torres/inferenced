"""Operator utility importing an already downloaded, pinned MiniLM snapshot offline."""
from __future__ import annotations
import argparse
import os
import shutil
import tempfile
from pathlib import Path

from .registry import Registry, canonical, checked_path, digest, fail, hash_file, strict_json, validate_contract, validate_entry, validate_graph

LEGACY_REVISION = "5f1b8cd78bc4fb444dd171e59b18f3a3af89a079"
LEGACY_HASHES = {
    "model.onnx": "bbd7b466f6d58e646fdc2bd5fd67b2f5e93c0b687011bd4548c420f7bd46f0c5",
    "tokenizer.json": "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0",
    "tokenizer_config.json": "bd2e06a5b20fd1b13ca988bedc8763d332d242381b4fbc98f8fead4524158f79",
    "config.json": "1b4d8e2a3988377ed8b519a31d8d31025a25f1c5f8606998e8014111438efcd7",
    "special_tokens_map.json": "5d5b662e421ea9fac075174bb0688ee0d9431699900b90662acd44b2a350503a",
}
REFERENCE_TEXTS = [
    "How do I approve a file change?", "The service keeps embedding sessions warm.",
    "Café naïve résumé — Unicode normalization.", "The quick brown fox jumps over the lazy dog.",
    "数据库如何管理嵌入向量？", "¿Cómo puedo consultar los documentos?", "مرحبا بالعالم", "Пример поиска документов",
    "Tabs\tand newlines\nare preserved before tokenization.", "Punctuation: [CLS] [SEP] (test) !? 123.45",
    "repeat repeat repeat", "repeat repeat repeat", "token " * 140,
    "A file quarantine can be restored using its approved recovery record.",
    "Qdrant stores searchable document vectors on the dedicated ext4 drive.", "Restarting a service requires an exact approved operation plan.",
]
RETRIEVAL_DOCS = [
    "Embedding models convert text into normalized numeric vectors for semantic search.",
    "The operator reviews and approves each privileged file change before execution.",
    "The vector database stores source lineage and deterministic chunk identifiers.",
    "Expired leases release warm inference sessions when no other clients use them.",
    "Disk health monitoring checks available storage and SMART error counters.",
    "The inference daemon uses a local Unix socket and does not download models.",
    "Database backups and rollback generations protect against interrupted migrations.",
    "Document ingestion rejects oversized chunks rather than silently truncating text.",
]
RETRIEVAL_QUERIES = ["How do I authorize editing a file?", "Why are long document chunks rejected?", "Can I restore an old vector database generation?", "How do applications contact the local inference service?"]


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".registry-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(canonical(value) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, 0o644)
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def import_legacy(destination, registry_path, source):
    """Verify original hashes, compute independent baseline, certify direct ONNX adapter."""
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    import fastembed
    import numpy as np
    from fastembed import TextEmbedding
    from .worker import Pipeline, execution_record
    if fastembed.__version__ != "0.7.4":
        fail("Legacy certification requires pinned FastEmbed 0.7.4")
    destination, registry_path, source = Path(destination).absolute(), Path(registry_path).absolute(), Path(source).absolute()
    if registry_path.exists():
        fail("Import refuses to replace an existing registry")
    destination.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".stage-", dir=destination))
    try:
        for name, expected in LEGACY_HASHES.items():
            # Original HuggingFace cache may contain links; copying bytes is allowed
            # only for this fixed source with immutable known SHA256 values.
            if hash_file(source / name) != expected:
                fail("Legacy snapshot does not match pinned provenance")
            shutil.copyfile(source / name, staging / name)
            os.chmod(staging / name, 0o644)
        baseline = TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2", specific_model_path=str(staging), local_files_only=True, threads=2, providers=["CPUExecutionProvider"])
        vectors = np.asarray(list(baseline.embed(REFERENCE_TEXTS, batch_size=8)), dtype=np.float64)
        doc_vectors = np.asarray(list(baseline.embed(RETRIEVAL_DOCS)), dtype=np.float64)
        query_vectors = np.asarray(list(baseline.query_embed(RETRIEVAL_QUERIES)), dtype=np.float64)
        fixture = {"version": 1, "baseline": {"fastembed": "0.7.4", "revision": LEGACY_REVISION, "provider": "CPUExecutionProvider", "vectors_dtype": "float64"}, "texts": REFERENCE_TEXTS, "vectors": vectors.tolist(), "retrieval": {"documents": RETRIEVAL_DOCS, "queries": RETRIEVAL_QUERIES, "expected_top_k": np.argsort(-(query_vectors @ doc_vectors.T), axis=1)[:, :3].tolist()}}
        _write_json(staging / "reference.json", fixture)
        contract = {
            "version": 1, "family": "sentence-transformers/all-MiniLM-L6-v2", "source_revision": LEGACY_REVISION,
            "baseline_graph_sha256": LEGACY_HASHES["model.onnx"], "task": "text_embedding", "languages": ["en", "other languages included for regression only; retrieval quality not certified"], "intended_uses": ["local semantic document retrieval"],
            "tokenizer": {"files": {k: v for k, v in LEGACY_HASHES.items() if k != "model.onnx"}, "max_length_source": "min(model_max_length,max_length)", "padding_token": "[PAD]", "padding_id": 0},
            "preprocessing": {"adapter": "bert_mean_l2_v1", "unicode": "tokenizer_json", "special_tokens": True, "padding": "batch_longest_right", "token_type_ids": "zeros"},
            "purposes": {"query": {"prefix": "", "suffix": "", "overflow": "truncate_right"}, "document": {"prefix": "", "suffix": "", "overflow": "reject"}},
            "max_input_tokens": 128, "pooling": "attention_mask_mean_float64", "normalization": "l2", "dimension": 384, "dtype": "float32", "distance": "cosine",
            "reference": {"version": 1, "path": "reference.json", "sha256": hash_file(staging / "reference.json"), "max_absolute_error": 0.00001, "minimum_cosine": 0.999999, "norm_tolerance": 0.00001, "retrieval_top_k": 3, "minimum_top_k_overlap": 1.0},
        }
        manifest = {"version": 1, "files": [{"path": p.name, "sha256": hash_file(p), "size": p.stat().st_size} for p in sorted(staging.iterdir())], "provenance": {"source": "https://huggingface.co/qdrant/all-MiniLM-L6-v2-onnx", "revision": LEGACY_REVISION, "license": "Apache-2.0", "imported_from": "operator-supplied local snapshot"}, "graph": {"path": "model.onnx", "inputs": ["input_ids", "attention_mask", "token_type_ids"], "outputs": ["last_hidden_state"], "allowed_domains": [""], "external_data": []}}
        validate_graph(staging, manifest)
        bundle_id, profile_id = digest("bundle", manifest), digest("semantic-profile", contract)
        execution = execution_record(contract, bundle_id)
        entry = {"profile_id": profile_id, "model_name": "minilm-local", "state": "APPROVED", "bundle_id": bundle_id, "bundle_path": str(staging), "contract": contract, "bundle_manifest": manifest, "execution": execution, "certificate": {}, "resident_memory_bytes": 512 * 1024**2, "load_memory_bytes": 768 * 1024**2}
        pipeline = Pipeline(entry)
        evidence = pipeline.compatibility(fixture)
        entry["certificate"] = {"version": 1, "profile_id": profile_id, "bundle_id": bundle_id, "execution_id": digest("execution", execution), "fixtures_sha256": contract["reference"]["sha256"], "status": "PASS", "evidence": evidence}
        bundle_root = destination / bundle_id.replace(":", "-")
        if bundle_root.exists():
            fail("Import refuses to replace an existing bundle")
        os.chmod(staging, 0o755)
        os.rename(staging, bundle_root)
        entry["bundle_path"] = str(bundle_root)
        _write_json(registry_path, {"version": 1, "revision": 1, "profiles": [entry]})
        Registry(registry_path).verify(profile_id)
        return {"registry": str(registry_path), "profile_id": profile_id, "bundle_id": bundle_id, "execution_id": digest("execution", execution), "evidence": evidence}
    finally:
        if staging.exists():
            shutil.rmtree(staging)



def certify(bundle_path, contract_path, manifest_path, model_name, proposal_path,
            production=False, resident_memory_bytes=512*1024**2,
            load_memory_bytes=768*1024**2):
    """Certify the supported adapter against operator-supplied independent vectors.

    No model download, custom adapter, or caller code is accepted. Reference
    fixtures must declare the supported FastEmbed 0.7.4 independent baseline.
    The resulting proposal is inert until separately published by exact digest.
    """
    import subprocess
    import sys
    import resource
    from .worker import execution_record
    bundle_path = checked_path(Path(bundle_path).absolute(), production, directory=True)
    contract_path, manifest_path, proposal_path = map(lambda p: Path(p).absolute(), (contract_path, manifest_path, proposal_path))
    if proposal_path.exists():
        fail("Certification refuses to replace an existing proposal")
    for path in (contract_path, manifest_path):
        if path.stat().st_size > 4*1024**2:
            fail("Certification input exceeds its size limit")
    contract, manifest = strict_json(contract_path.read_bytes()), strict_json(manifest_path.read_bytes())
    validate_contract(contract)
    fixture = strict_json((bundle_path / contract['reference']['path']).read_bytes())
    if not isinstance(fixture, dict) or not isinstance(fixture.get('baseline'), dict) or fixture['baseline'].get('fastembed') != '0.7.4':
        fail("Certification requires independent FastEmbed 0.7.4 reference fixtures")
    if fixture['baseline'].get('revision') != contract['source_revision'] or fixture['baseline'].get('provider') != 'CPUExecutionProvider':
        fail("Reference fixture provenance differs from semantic contract")
    profile_id, bundle_id = digest('semantic-profile', contract), digest('bundle', manifest)
    execution = execution_record(contract, bundle_id)
    candidate = {'profile_id': profile_id, 'model_name': model_name, 'state': 'APPROVED',
                 'bundle_id': bundle_id, 'bundle_path': str(bundle_path), 'contract': contract,
                 'bundle_manifest': manifest, 'execution': execution,
                 'resident_memory_bytes': resident_memory_bytes, 'load_memory_bytes': load_memory_bytes,
                 'certificate': {'version':1, 'profile_id':profile_id, 'bundle_id':bundle_id,
                    'execution_id':digest('execution',execution), 'fixtures_sha256':contract['reference']['sha256'],
                    'status':'PASS', 'evidence': {'maximum_absolute_error':0.0, 'minimum_cosine':1.0,
                    'maximum_norm_error':0.0, 'minimum_top_k_overlap':1.0,
                    'fixture_count':len(fixture.get('texts',[])), 'engine':'direct_onnx_against_fastembed_0.7.4'}}}
    # This temporary expected certificate is never published: the isolated
    # evaluator must recompute all numerical evidence before proposal creation.
    validate_entry(candidate)
    if not 64*1024**2 <= resident_memory_bytes <= load_memory_bytes <= 1536*1024**2:
        fail("Certification memory budget exceeds the supported validation envelope")
    root = Path(__file__).resolve().parent.parent
    with tempfile.TemporaryDirectory(prefix='si-certify-') as temporary:
        registry = Path(temporary) / 'candidate.json'
        _write_json(registry, {'version':1, 'revision':1, 'profiles':[candidate]})
        command = ['/usr/bin/bwrap', '--unshare-all', '--die-with-parent', '--new-session', '--clearenv', '--cap-drop', 'ALL', '--proc','/proc','--dev','/dev','--tmpfs','/tmp']
        for path in dict.fromkeys(['/usr','/lib','/lib64',sys.base_prefix,sys.prefix,str(Path(sys.executable).parent.parent),str(root),str(bundle_path)]):
            if Path(path).exists():
                command += ['--ro-bind',path,path]
        command += ['--ro-bind',str(registry),str(registry), '--ro-bind',str(root/'system_inference/data/machine-id'),'/etc/machine-id',
                    '--chdir','/tmp',
                    '--setenv','OPENBLAS_NUM_THREADS','1','--setenv','HOME','/tmp']
        if production and os.getuid()!=0:
            command += ['--setenv','SYSTEM_INFERENCE_ISOLATED_WORKER','1','--setenv','SYSTEM_INFERENCE_HOST_UID',str(os.getuid())]
        script = ("import sys;sys.path.insert(0,"+repr(str(root))+");"
                  "from system_inference.registry import Registry,strict_json,canonical,isolated_worker_context;"
                  "from system_inference.worker import Pipeline;from pathlib import Path;"
                  "r=Registry(sys.argv[1]);r.production="+repr(production)+";"
                  "r._isolated_worker=isolated_worker_context() if r.production else False;"
                  "e=r.verify(sys.argv[2]);p=Pipeline(e);"
                  "f=strict_json((Path(e['bundle_path'])/e['contract']['reference']['path']).read_bytes());"
                  "print(canonical(p.compatibility(f)).decode())")
        command += [sys.executable,'-I','-c',script,str(registry),profile_id]
        def limits():
            resource.setrlimit(resource.RLIMIT_CORE,(0,0))
            resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
            resource.setrlimit(resource.RLIMIT_CPU,(30,30))
            resource.setrlimit(resource.RLIMIT_FSIZE,(8*1024**2,8*1024**2))
        result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, timeout=45, preexec_fn=limits)
        if result.returncode != 0 or result.stderr or len(result.stdout)>8192:
            fail("Isolated model certification failed; no proposal was published")
        candidate['certificate']['evidence'] = strict_json(result.stdout)
    validate_entry(candidate)
    body = {'version':1,'entry':candidate}
    proposal = body | {'approval_digest':digest('approval-proposal',body)}
    _write_json(proposal_path,proposal)
    return {'proposal':str(proposal_path),'approval_digest':proposal['approval_digest'],
            'profile_id':profile_id,'execution_id':candidate['certificate']['execution_id'],
            'evidence':candidate['certificate']['evidence']}


def publish(proposal_path, registry_path, approve_digest, expected_revision,
            production=False, audit_file=None, execution_variant=False):
    """Append an explicitly approved immutable profile; never retarget an ID."""
    import fcntl
    import time
    if production and os.geteuid()!=0:
        fail("Production registry publication requires the operator's root authentication")
    proposal_path, registry_path = Path(proposal_path).absolute(), Path(registry_path).absolute()
    if proposal_path.stat().st_size > 4*1024**2:
        fail("Proposal exceeds the registry limit")
    proposal = strict_json(proposal_path.read_bytes())
    if not isinstance(proposal,dict) or set(proposal)!={'version','entry','approval_digest'} or proposal['version']!=1:
        fail("Invalid approval proposal")
    actual = digest('approval-proposal',{'version':1,'entry':proposal['entry']})
    if approve_digest != actual or proposal['approval_digest'] != actual:
        fail("The explicit approval digest does not match the proposal")
    validate_entry(proposal['entry'])
    if type(expected_revision) is not int or expected_revision<1:
        fail("An exact expected registry revision is required")
    if production:
        checked_path(registry_path,True)
        if not audit_file:
            fail("Production publication requires a durable administrator audit file")
    audit = Path(audit_file).absolute() if audit_file else registry_path.with_suffix('.audit.jsonl')
    if production:
        checked_path(audit.parent,True,directory=True)
        if audit.exists():checked_path(audit,True)
    lock_path = registry_path.with_suffix('.lock')
    flags = os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW
    with os.fdopen(os.open(lock_path,flags,0o600),'a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        registry = Registry(registry_path,production)
        if registry.revision != expected_revision:
            fail("Registry changed after review; prepare a new publication approval")
        entry=proposal['entry']
        if entry['profile_id'] in registry.profiles:
            primary=registry.get(entry['profile_id'])
            if not execution_variant:fail('Profile already exists; explicitly publish an execution variant')
            if primary['contract']!=entry['contract'] or primary['model_name']!=entry['model_name']:fail('Execution variant changes logical model')
            if entry['certificate']['execution_id'] in registry.executions[entry['profile_id']]:fail('Execution already exists')
            registry.executions[entry['profile_id']][entry['certificate']['execution_id']]=entry
        else:
            if execution_variant:fail('Execution variant requires an existing profile')
            if entry['model_name'] in registry.names:fail('Readable model name is already registered')
            registry.profiles[entry['profile_id']]=entry
            registry.executions[entry['profile_id']]={entry['certificate']['execution_id']:entry}
        # Certification already parsed the exact manifest in isolation. Root
        # publication rehashes immutable bytes without loading native ONNX parsers.
        registry.verify(entry['profile_id'],inspect_graph=False,execution_id=entry['certificate']['execution_id'])
        # Runtime identity is checked at each worker start; publication additionally
        # demands this host's current certified execution identity.
        from .worker import execution_record
        if execution_record(entry['contract'],entry['bundle_id'],entry['execution']) != entry['execution']:
            fail("Execution changed since certification")
        updated=registry.document(registry.revision+1)
        if len(updated['profiles'])>64 or len(canonical(updated))+1>4*1024**2:
            fail('Publication would exceed the registry capacity')
        event={'version':1,'event':'registry_append_commit_intent','time':time.time(),
               'prior_revision':registry.revision,'new_revision':registry.revision+1,
               'profile_id':entry['profile_id'],'approval_digest':actual}
        descriptor=os.open(audit,os.O_WRONLY|os.O_CREAT|os.O_APPEND|os.O_NOFOLLOW,0o600)
        try:
            pending=memoryview(canonical(event)+b'\n')
            while pending:
                written=os.write(descriptor,pending)
                if written<=0:raise OSError('Audit write did not complete')
                pending=pending[written:]
            os.fsync(descriptor)
        finally:os.close(descriptor)
        directory=os.open(audit.parent,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(directory)
        finally:os.close(directory)
        _write_json(registry_path,updated)
    return {'published':True,'registry_revision':registry.revision+1,'profile_id':entry['profile_id'],
            'policy_note':'Client permissions and warm residency remain separately configured by the operator.'}



def revoke(registry_path, profile_id, expected_revision, reason, audit_file,
           production=True, execution_id=None):
    """Operator-only state transition; deliberately does not load model artifacts.

    A corrupt/missing bundle must remain revocable. Original registry ownership,
    strict contract/certificate identities, shared publication lock and expected
    revision protect this authority-changing operation.
    """
    import fcntl
    import time
    if production and os.geteuid()!=0:
        fail("Production registry revocation requires the operator's root authentication")
    if not isinstance(reason,str) or not reason.strip() or len(reason)>512:
        fail("Revocation requires a bounded human reason")
    try:
        if len(reason.encode('utf-8'))>2048:
            fail("Revocation reason exceeds the UTF-8 byte limit")
    except UnicodeError:
        fail("Revocation reason must be valid UTF-8")
    if type(expected_revision) is not int or expected_revision<1:
        fail("An exact expected registry revision is required")
    if not audit_file:
        fail("Revocation requires a durable administrator audit file")
    registry_path=Path(registry_path).absolute()
    audit=Path(audit_file).absolute()
    if production:
        checked_path(registry_path,True)
        checked_path(audit.parent,True,directory=True)
        if audit.exists():checked_path(audit,True)
    lock_path=registry_path.with_suffix('.lock')
    if production and lock_path.exists():checked_path(lock_path,True)
    descriptor=os.open(lock_path,os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
    with os.fdopen(descriptor,'a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if production:checked_path(registry_path,True)
        # The authoritative registry itself was checked on the host. Loading it
        # without bundle ownership inspection lets the operator revoke damaged
        # or unavailable artifacts instead of requiring their repair first.
        registry=Registry(registry_path,production=False)
        if registry.revision!=expected_revision:
            fail("Registry changed after review; review the current revision before revoking")
        if profile_id not in registry.profiles:
            fail("Requested profile is not registered","PROFILE_NOT_FOUND")
        entry=registry.executions[profile_id].get(execution_id) if execution_id else registry.profiles[profile_id]
        if entry is None:fail('Execution is not registered','BACKEND_UNAVAILABLE')
        if entry['state']=='REVOKED':
            fail("Requested profile is already revoked","PROFILE_REVOKED")
        if entry['state']!='APPROVED':
            fail("Only an approved profile can be revoked","BACKEND_UNAVAILABLE")
        if execution_id:
            if entry.get('execution_state')=='REVOKED':fail('Execution already revoked','BACKEND_UNAVAILABLE')
            entry['execution_state']='REVOKED'
        else:entry['state']='REVOKED'
        updated=registry.document(registry.revision+1)
        event={'version':1,'event':'registry_revoke_commit_intent','time':time.time(),
               'prior_revision':registry.revision,'new_revision':registry.revision+1,
               'profile_id':profile_id,'execution_id':execution_id,'reason':reason.strip(),'effective_uid':os.geteuid()}
        descriptor=os.open(audit,os.O_WRONLY|os.O_CREAT|os.O_APPEND|os.O_NOFOLLOW,0o600)
        try:
            pending=memoryview(canonical(event)+b'\n')
            while pending:
                written=os.write(descriptor,pending)
                if written<=0:raise OSError('Audit write did not complete')
                pending=pending[written:]
            os.fsync(descriptor)
        finally:os.close(descriptor)
        directory=os.open(audit.parent,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(directory)
        finally:os.close(directory)
        _write_json(registry_path,updated)
    return {'revoked':True,'registry_revision':registry.revision+1,'profile_id':profile_id,
            'effect':'New leases and requests are denied; queued/running results are discarded when the supervisor applies this revision.'}


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser("import-legacy")
    command.add_argument("--source", required=True, help="Local directory containing the pinned MiniLM snapshot")
    command.add_argument("--destination", required=True)
    command.add_argument("--registry", required=True)
    command = sub.add_parser('certify')
    for flag in ('bundle','contract','manifest','model-name','proposal'):
        command.add_argument('--'+flag,required=True)
    command.add_argument('--production',action='store_true')
    command.add_argument('--resident-memory-mib',type=int,default=512)
    command.add_argument('--load-memory-mib',type=int,default=768)
    command = sub.add_parser('publish')
    for flag in ('proposal','registry','approve-digest'):
        command.add_argument('--'+flag,required=True)
    command.add_argument('--expected-revision',type=int,required=True)
    command.add_argument('--production',action='store_true')
    command.add_argument('--audit-file')
    command.add_argument('--execution-variant',action='store_true')
    command = sub.add_parser('revoke')
    for flag in ('registry','profile','reason','audit-file'):
        command.add_argument('--'+flag,required=True)
    command.add_argument('--expected-revision',type=int,required=True)
    command.add_argument('--execution-id')
    command.add_argument('--development',action='store_true',help='Only for disposable non-production registries')
    args = parser.parse_args(argv)
    if args.command=='import-legacy':
        result=import_legacy(args.destination,args.registry,args.source)
    elif args.command=='certify':
        result=certify(args.bundle,args.contract,args.manifest,args.model_name,args.proposal,args.production,
                       args.resident_memory_mib*1024**2,args.load_memory_mib*1024**2)
    elif args.command=='publish':
        result=publish(args.proposal,args.registry,args.approve_digest,args.expected_revision,args.production,args.audit_file,execution_variant=args.execution_variant)
    else:
        result=revoke(args.registry,args.profile,args.expected_revision,args.reason,args.audit_file,production=not args.development,execution_id=args.execution_id)
    print(canonical(result).decode())


if __name__ == "__main__":
    main()

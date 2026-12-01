"""Atomic model/name/grant catalogue with immutable semantic identities."""
from __future__ import annotations
import copy
import fcntl
import json
import os
from pathlib import Path
import re
import tempfile
import time
from ..protocol import Fault, strict_loads
from ..registry import canonical, digest

NAME = re.compile(r'^[a-z0-9][a-z0-9._-]{0,63}$')
IDENTITY = re.compile(r'^sha256:[0-9a-f]{64}$')


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.'+path.name+'-', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(canonical(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY|os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(temporary).unlink(missing_ok=True)


class Catalogue:
    def __init__(self, path, *, initial=None):
        self.path = Path(path)
        self.error = None
        self.document = None
        if not self.path.exists():
            atomic_json(self.path, initial or {'version': 3, 'generation': 1, 'models': {}, 'names': {}, 'grants': {}})
        self.refresh(required=True)

    @property
    def generation(self):
        return self.document['generation']

    @staticmethod
    def validate(doc):
        if not isinstance(doc, dict) or not {'version','generation','models','names','grants'} <= set(doc) or set(doc)-{'version','generation','models','names','grants','name_defaults'} or doc['version'] != 3 or type(doc['generation']) is not int or doc['generation'] < 1:
            raise Fault('PROFILE_MISMATCH', 'Invalid catalogue generation')
        if any(not isinstance(doc[k], dict) for k in ('models','names','grants')) or len(doc['models']) > 256 or len(doc['names']) > 512:
            raise Fault('PROFILE_MISMATCH', 'Catalogue exceeds its record limits')
        for identity, model in doc['models'].items():
            if not IDENTITY.fullmatch(identity) or not isinstance(model, dict) or model.get('model_id') != identity or model.get('state') not in ('APPROVED','REVOKED') or model.get('task') not in ('embedding','scoring','transcription','generation','tensor'):
                raise Fault('PROFILE_MISMATCH', 'Invalid model record')
        for name, identity in doc['names'].items():
            if not NAME.fullmatch(name) or identity not in doc['models']:
                raise Fault('PROFILE_MISMATCH', 'Invalid model name binding')
        defaults=doc.get('name_defaults',{})
        if not isinstance(defaults,dict) or any(name not in doc['names'] for name in defaults):raise Fault('PROFILE_MISMATCH','Invalid named defaults')
        from .validation import validator
        import jsonschema
        for value in defaults.values():
            try:jsonschema.Draft202012Validator(validator('model-recipe.schema.json').schema['properties']['defaults']).validate(value)
            except jsonschema.ValidationError:raise Fault('PROFILE_MISMATCH','Invalid scheduling defaults') from None
        for uid, identities in doc['grants'].items():
            if not uid.isdecimal() or not isinstance(identities, list) or len(identities) > 256 or any(v not in doc['models'] for v in identities):
                raise Fault('PROFILE_MISMATCH', 'Invalid caller grant')

    def refresh(self, required=False):
        try:
            if self.path.is_symlink() or self.path.stat().st_size > 8*1024**2:
                raise Fault('PROFILE_MISMATCH', 'Invalid catalogue storage')
            doc = strict_loads(self.path.read_text())
            self.validate(doc)
            if self.document and (doc['generation'] < self.generation or doc['generation'] == self.generation and doc != self.document):
                raise Fault('PROFILE_MISMATCH', 'Catalogue generation regressed')
            self.document, self.error = doc, None
        except (OSError, ValueError, TypeError, Fault) as error:
            self.error = 'CATALOGUE_RELOAD_FAILED'
            if required:
                raise Fault('PROFILE_MISMATCH', 'Catalogue could not be validated') from error

    def resolve(self, uid, reference, *, allow_revoked=False):
        self.refresh()
        identity = self.document['names'].get(reference, reference)
        model = self.document['models'].get(identity)
        if not model or identity not in self.document['grants'].get(str(uid), []):
            raise Fault('UNAUTHORIZED', 'Model unavailable for this caller')
        if model['state'] != 'APPROVED' and not allow_revoked:
            raise Fault('NOT_CERTIFIED', 'Model is revoked')
        return copy.deepcopy(model)

    def summaries(self, uid):
        self.refresh()
        results = []
        for name, identity in sorted(self.document['names'].items()):
            if identity not in self.document['grants'].get(str(uid), []):
                continue
            model = self.document['models'][identity]
            results.append({'name': name, 'model_id': identity, 'task': model['task'], 'state': model['state'],
                            'source': model.get('source'), 'legacy_profile_id': model.get('legacy_profile_id')})
        return results

    def commit(self, uid, name, model, *, expected=None, replace=False, defaults=None):
        if not NAME.fullmatch(name):
            raise Fault('PROTOCOL_ERROR', 'Invalid model name')
        lock = os.open(self.path.with_suffix('.lock'), os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW, 0o600)
        with os.fdopen(lock, 'a+b') as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            self.refresh(required=True)
            if expected is not None and expected != self.generation:
                raise Fault('PROFILE_MISMATCH', 'Catalogue changed before publication')
            doc = copy.deepcopy(self.document)
            identity = model['model_id']
            old = doc['names'].get(name)
            if old and old != identity and not replace:
                raise Fault('NAME_CONFLICT', 'Name is already registered to another model')
            if identity in doc['models'] and doc['models'][identity] != model:
                prior=doc['models'][identity]
                if {k:v for k,v in prior.items() if k not in ('variants','artifact_path')} != {k:v for k,v in model.items() if k not in ('variants','artifact_path')}:
                    raise Fault('PROFILE_MISMATCH', 'An immutable model contract cannot be replaced')
                old={v['execution']['execution_id']:v for v in prior.get('variants',[])}
                added={v['execution']['execution_id']:v for v in model.get('variants',[])}
                certificate_fields={'performance','evidence','reference_sha256','certification_history'}
                for key,value in old.items():
                    if key not in added or {k:v for k,v in value.items() if k not in certificate_fields}!={k:v for k,v in added[key].items() if k not in certificate_fields}:raise Fault('PROFILE_MISMATCH','Existing execution contract cannot be replaced')
                    previous={k:value[k] for k in ('performance','evidence','reference_sha256')}
                    current={k:added[key][k] for k in ('performance','evidence','reference_sha256')}
                    if previous!=current and previous not in added[key].get('certification_history',[]):raise Fault('PROFILE_MISMATCH','Recertification must preserve earlier evidence')
                for variant in added.values():
                    execution=variant['execution']
                    if not variant.get('certified') or execution.get('model_id')!=identity or execution.get('artifact_id')!=model['artifact_id'] or digest('natural-execution-v1',{k:v for k,v in execution.items() if k!='execution_id'})!=execution['execution_id']:
                        raise Fault('PROFILE_MISMATCH','Invalid added execution identity')
            grants = set(doc['grants'].get(str(uid), []));grants.add(identity)
            doc['models'][identity] = model
            doc['names'][name] = identity
            if defaults is not None:doc.setdefault('name_defaults',{})[name]=copy.deepcopy(defaults)
            doc['grants'][str(uid)] = sorted(grants)
            if doc == self.document:
                return {'registered': True, 'name': name, 'model_id': identity, 'catalogue_generation': self.generation, 'idempotent': True}
            doc['generation'] += 1
            self.validate(doc)
            if len(canonical(doc)) > 8*1024**2:
                raise Fault('RESOURCE_EXHAUSTED', 'Catalogue storage limit exceeded')
            journal = self.path.with_suffix('.audit.jsonl')
            descriptor = os.open(journal, os.O_WRONLY|os.O_CREAT|os.O_APPEND|os.O_NOFOLLOW, 0o600)
            with os.fdopen(descriptor, 'ab') as audit:
                audit.write(canonical({'event':'publish_intent','uid':uid,'name':name,'model_id':identity,'generation':doc['generation'],'time':time.time()})+b'\n')
                audit.flush();os.fsync(audit.fileno())
            atomic_json(self.path, doc)
            self.document = doc
            return {'registered': True, 'name': name, 'model_id': identity, 'catalogue_generation': self.generation, 'caller_access': True}


def legacy_catalogue(registry, identities):
    models, names, grants = {}, {}, {}
    for profile, entry in registry.profiles.items():
        contract = entry['contract']
        task = 'tensor' if contract['task'] == 'onnx_tensor' else 'embedding'
        model = {'model_id': profile, 'state': entry['state'], 'task': task,
                 'legacy_profile_id': profile, 'vector_space_id': profile if task == 'embedding' else None,
                 'source': {'repository': contract['family'], 'revision': contract['source_revision']},
                 'contract': contract, 'recipe': 'legacy.'+contract.get('preprocessing',{}).get('adapter','tensor')}
        models[profile] = model
        names[entry['model_name']] = profile
    for uid, rules in identities.items():
        grants[uid] = [profile for profile in rules['profiles'] if profile in models]
    return {'version': 3, 'generation': 1, 'models': models, 'names': names, 'grants': grants}

"""Validate specification syntax/examples only; never execute service/model work."""
from pathlib import Path
from copy import deepcopy
import json
import hashlib
import re
from urllib.parse import unquote
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parent

def strict_load(path):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f'duplicate key: {key}')
            result[key] = value
        return result
    def reject(value):
        raise ValueError(f'non-finite JSON constant: {value}')
    return json.loads(path.read_text(), object_pairs_hook=pairs, parse_constant=reject)


def main():
    validators = {}
    valid = []
    rejected = []
    for path in sorted((ROOT / 'schemas').glob('*.schema.json')):
        schema = strict_load(path)
        Draft202012Validator.check_schema(schema)
        validators[path.name.removesuffix('.schema.json')] = Draft202012Validator(schema)
    examples = {}
    for path in sorted((ROOT / 'examples').glob('*.json')):
        value = strict_load(path)
        validators['source-inventory' if path.stem.startswith('source-inventory') else path.stem].validate(value)
        examples[path.stem] = value
        valid.append(path.name)

    def negative(name, schema_name, modify):
        value = deepcopy(examples[schema_name])
        modify(value)
        if not list(validators[schema_name].iter_errors(value)):
            raise AssertionError(f'negative example accepted: {name}')
        rejected.append(name)

    for path in ('/etc/passwd', '../weights', 'onnx/../../weights', 'a//b', 'a/./b', 'a\\b', 'a/..', 'dir/', 'bad\0path'):
        negative('unsafe inventory path ' + repr(path), 'source-inventory', lambda x, path=path: x['files'][0].update(path=path))
    negative('missing pinned provenance revision', 'source-inventory', lambda x: x['sources'][0]['origin'].update(revision=''))
    negative('fetch instruction instead of provenance', 'source-inventory', lambda x: x['sources'][0].update(origin={'kind':'url','url':'https://example.org/model'}))
    negative('HF credential in inventory', 'source-inventory', lambda x: x['sources'][0]['origin'].update(token='fake-token'))
    negative('asset exceeds 64 GiB', 'source-inventory', lambda x: x['files'][0].update(encoded_bytes=68719476737))
    negative('negative asset size', 'source-inventory', lambda x: x['files'][0].update(encoded_bytes=-1))
    negative('malformed upstream checksum', 'source-inventory', lambda x: x['files'][0].update(upstream_sha256='not-a-checksum'))
    negative('empty source inventory', 'source-inventory', lambda x: x.update(files=[]))
    negative('command supplied to planner', 'preparation-request', lambda x: x.update(command='python model.py'))
    negative('local host path supplied to planner', 'preparation-request', lambda x: x.update(path='/tmp/model'))
    negative('registration side effect supplied to planner', 'preparation-request', lambda x: x.update(name='surprise'))
    negative('unsupported task', 'preparation-request', lambda x: x.update(task='training'))
    negative('unsupported target', 'preparation-request', lambda x: x.update(targets=['tpu']))
    negative('duplicate target', 'preparation-request', lambda x: x.update(targets=['cpu','cpu']))
    negative('zero preparation deadline', 'preparation-request', lambda x: x.update(timeout_ms=0))
    negative('untyped override object', 'preparation-request', lambda x: x.update(overrides={'processor.code':{'module':'x'}}))
    negative('missing compare-and-swap binding', 'registration-commit', lambda x: x.pop('expected_name_binding'))
    negative('malformed old model ID', 'registration-commit', lambda x: x.update(expected_name_binding='speech'))
    negative('caller impersonation field', 'registration-commit', lambda x: x.update(uid=0))
    negative('unknown name default', 'registration-commit', lambda x: x['name_defaults'].update(tokenizer='other'))
    negative('weak operation key', 'registration-commit', lambda x: x.update(idempotency_key='a'))

    negative('old opaque package_id registration field', 'registration-commit', lambda x: x.update(package_id='pkg_'+'A'*24))
    negative('bare model ID cannot compare full name binding', 'registration-commit', lambda x: x.update(expected_name_binding='sha256:'+'a'*64))
    negative('package handle used as immutable manifest identity', 'model-manifest', lambda x: x.update(package_id='pkg_'+'A'*24))
    negative('absolute ONNX path', 'model-manifest', lambda x: x['networks']['encoder'].update(graph='/tmp/model.onnx'))
    negative('manifest self-reference in payload list', 'model-manifest', lambda x: x['files'][0].update(path='model.json'))
    negative('payload beneath reserved manifest name', 'model-manifest', lambda x: x['files'][0].update(path='model.json/weights'))
    negative('payload path contains control character', 'model-manifest', lambda x: x['files'][0].update(path='networks/encoder\x01.onnx'))
    negative('arbitrary processor module field', 'model-manifest', lambda x: x['processors']['input'].update(module='model.py'))
    negative('activation grant in portable manifest', 'model-manifest', lambda x: x.update(grants=[{'uid':0}]))
    negative('vector-space ID on non-embedding task', 'model-manifest', lambda x: x.update(task='generation'))
    negative('mutable name in portable manifest', 'model-manifest', lambda x: x.update(name='search'))
    negative('catalogue points to arbitrary filesystem path', 'catalogue', lambda x: next(iter(x['packages'].values())).update(path='/tmp/model'))
    negative('nonpositive catalogue generation', 'catalogue', lambda x: x.update(generation=0))
    negative('invalid immutable package key', 'catalogue', lambda x: x['packages'].update({'search':next(iter(x['packages'].values()))}))
    negative('invalid caller UID', 'catalogue', lambda x: x['grants'][0].update(uid=-1))
    negative('incomplete exact name binding', 'catalogue', lambda x: x['names']['search'].pop('package_id'))

    # Example metadata checks do not validate actual model bytes or recipes.
    manifest = deepcopy(examples['model-manifest'])
    package_id = manifest.pop('package_id')
    canonical = json.dumps(manifest, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()
    assert package_id == 'sha256:' + hashlib.sha256(b'inferenced-package-v1\0' + canonical).hexdigest()
    catalogue = examples['catalogue']
    package = catalogue['packages'][package_id]
    assert package['manifest_sha256'] == hashlib.sha256((ROOT/'examples/model-manifest.json').read_bytes()).hexdigest()
    assert package['model_id'] == manifest['model_id']
    assert package['artifact_id'] == manifest['artifact_id']
    assert catalogue['names']['search']['package_id'] == package_id
    assert catalogue['names']['search']['model_id'] == manifest['model_id']
    assert catalogue['models'][manifest['model_id']]['vector_space_id'] == manifest['vector_space_id']
    assert package_id in catalogue['models'][manifest['model_id']]['package_ids']
    for execution in catalogue['executions'].values():
        assert execution['model_id'] == manifest['model_id']
        assert execution['artifact_id'] == manifest['artifact_id']
        assert package_id in execution['package_ids']

    for text in ('{"a":1,"a":2}', '{"a":NaN}'):
        # Exercise the same strict loader without temporary filesystem writes.
        def pairs(items):
            if len(dict(items)) != len(items):
                raise ValueError('duplicate key')
            return dict(items)
        try:
            json.loads(text, object_pairs_hook=pairs, parse_constant=lambda s: (_ for _ in ()).throw(ValueError(s)))
        except ValueError:
            rejected.append('strict JSON ' + text)
        else:
            raise AssertionError('non-strict JSON accepted')

    links = 0
    for path in ROOT.rglob('*.md'):
        for target in re.findall(r'\]\(([^)]+)\)', path.read_text()):
            if '://' in target or target.startswith('#'):
                continue
            target = unquote(target.split('#', 1)[0])
            # validation.json is generated by this script.
            if target and (path.parent / target).resolve() != ROOT / 'validation.json':
                if not (path.parent / target).exists():
                    raise AssertionError(f'broken link {path.name}: {target}')
            links += 1
    report = {'status':'SPECIFICATION_VALIDATION_PASS',
              'scope':'JSON Schema syntax, authoring examples, negative syntax fixtures, strict JSON and local Markdown links only; no daemon implementation, model, hardware or deployment acceptance',
              'schemas':sorted(validators), 'valid_examples':valid,
              'rejected_examples':rejected, 'relative_markdown_links_checked':links, 'storage_example_digest_and_references':'PASS (example metadata only; no real payloads or runtime certificates)',
              'semantic_validation':'Required separately: UID authority, cross-file/source references, path normalization uniqueness, canonical hashes, resource limits, state transitions, recipe compatibility and execution fidelity.'}
    (ROOT / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'status':report['status'], 'schemas':len(validators), 'valid_examples':len(valid), 'rejected_examples':len(rejected), 'relative_links':links}))

if __name__ == '__main__':
    main()

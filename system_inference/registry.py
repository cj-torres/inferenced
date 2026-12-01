"""Strict, immutable embedding identities and operator-owned bundle validation."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
from pathlib import Path, PurePosixPath

ID = re.compile(r"sha256:[0-9a-f]{64}\Z")
HEX = re.compile(r"[0-9a-f]{64}\Z")
ENTRY_KEYS = {"profile_id", "model_name", "state", "bundle_id", "bundle_path", "contract", "bundle_manifest", "execution", "certificate", "resident_memory_bytes", "load_memory_bytes"}
CONTRACT_KEYS = {"version", "family", "source_revision", "baseline_graph_sha256", "task", "languages", "intended_uses", "tokenizer", "preprocessing", "purposes", "max_input_tokens", "pooling", "normalization", "dimension", "dtype", "distance", "reference"}
EXECUTION_KEYS = {"version", "bundle_id", "runtime", "provider", "provider_options", "device", "precision", "graph_optimization", "intra_op_threads", "inter_op_threads", "shape_constraints", "adapter_sha256", "compile_cache_key"}
CERT_KEYS = {"version", "profile_id", "bundle_id", "execution_id", "fixtures_sha256", "status", "evidence"}


class RegistryError(Exception):
    def __init__(self, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.code, self.message, self.retryable = code, message, retryable


def fail(message="Registry or approved bundle is invalid", code="BACKEND_INCOMPATIBLE"):
    raise RegistryError(code, message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(domain, value):
    return "sha256:" + hashlib.sha256(("system-inference/" + domain + "/v1\n").encode() + canonical(value)).hexdigest()


def hash_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def strict_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                fail("Duplicate JSON key", "PROTOCOL_ERROR")
            result[key] = value
        return result
    def constant(_):
        fail("Nonfinite JSON number", "PROTOCOL_ERROR")
    try:
        result = json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)
        canonical(result)  # Reject overflowed float exponents and invalid UTF-8 surrogate values.
        return result
    except RegistryError:
        raise
    except (ValueError, TypeError, UnicodeError, RecursionError):
        fail("Malformed JSON", "PROTOCOL_ERROR")


def keys(value, expected):
    if not isinstance(value, dict) or set(value) != set(expected):
        fail("Missing or unknown registry fields")


def integer(value, minimum=1, maximum=2**63 - 1):
    if type(value) is not int or not minimum <= value <= maximum:
        fail("Invalid bounded registry integer")


def identifier(value):
    if not isinstance(value, str) or not ID.fullmatch(value):
        fail("Invalid content identity")


def safe_relative(value):
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        fail("Invalid artifact path")
    path = PurePosixPath(value)
    if path.is_absolute() or any(p in {"", ".", ".."} for p in value.split("/")):
        fail("Artifact path escapes bundle")
    return path


def isolated_worker_context():
    """Validate the fixed launcher contract for an unprivileged worker namespace.

    Bubblewrap nests user namespaces, so uid_map's outside UID may be zero in
    the intermediate namespace. The supervisor supplies its initial-host UID;
    this is a launch assertion, never caller authorization. Actual safety also
    requires host-side root ownership checks and read-only unmapped-root leaves.
    """
    if os.environ.get("SYSTEM_INFERENCE_ISOLATED_WORKER") != "1":
        return False
    expected = os.environ.get("SYSTEM_INFERENCE_HOST_UID", "")
    try:
        if not expected.isdigit() or not 0 < int(expected) < 2**32-1 or int(expected) == 65534 or os.getuid() != int(expected) or os.geteuid() != int(expected):
            fail("Invalid isolated worker identity")
        mappings = [tuple(map(int, line.split())) for line in Path("/proc/self/uid_map").read_text().splitlines()]
        if len(mappings) != 1 or len(mappings[0]) != 3 or mappings[0][0] != int(expected) or mappings[0][2] != 1:
            fail("Production worker requires a single unprivileged UID namespace")
        # The single mapped namespace UID is nonzero; namespace root is absent.
        status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines() if ":" in line)
        if int(status["CapEff"].strip(),16) != 0 or status["NoNewPrivs"].strip() != "1":
            fail("Production worker must have no effective capabilities and no-new-privileges")
    except (OSError, ValueError, KeyError):
        fail("Cannot establish isolated worker namespace")
    return True


def checked_path(path, production=False, directory=False, *, isolated_worker=False):
    path = Path(path)
    if not path.is_absolute():
        fail("Bundle and registry paths must be absolute")
    current = Path(path.anchor)
    for component in path.parts[1:]:
        current = current / component
        try:
            meta = current.lstat()
        except OSError:
            fail("Approved artifact is unavailable")
        if stat.S_ISLNK(meta.st_mode):
            fail("Symlinked registry or bundle path denied")
        if production and not isolated_worker and (meta.st_uid != 0 or meta.st_mode & 0o022):
            fail("Production artifacts must be root-owned and immutable to service accounts")
    if production and isolated_worker:
        # st_uid 65534 is accepted only inside the validated launcher namespace,
        # after the host supervisor checked the original UID0 tree. A readonly
        # bind alone does not make a host-writable file an approved artifact.
        if meta.st_uid != 65534 or meta.st_mode & 0o022 or not os.statvfs(path).f_flag & os.ST_RDONLY:
            fail("Worker artifacts must be read-only mounts of protected host-root files")
    if directory:
        if not path.is_dir():
            fail("Bundle root is not a directory")
    elif not stat.S_ISREG(meta.st_mode) or meta.st_nlink != 1:
        fail("Artifact must be a regular unlinked file")
    return path


def validate_contract(contract):
    if isinstance(contract, dict) and contract.get("task") == "onnx_tensor":
        from .tensors import validate_contract as validate_tensor_contract
        return validate_tensor_contract(contract)
    keys(contract, CONTRACT_KEYS)
    if contract["version"] != 1 or contract["task"] != "text_embedding":
        fail("Unsupported semantic contract")
    if not HEX.fullmatch(str(contract["baseline_graph_sha256"])):
        fail("Invalid graph digest")
    for key in ("family", "source_revision"):
        if not isinstance(contract[key], str) or not 1 <= len(contract[key]) <= 256:
            fail("Invalid model lineage")
    for key in ("languages", "intended_uses"):
        if not isinstance(contract[key], list) or not all(isinstance(v, str) and len(v) <= 256 for v in contract[key]):
            fail("Invalid descriptive metadata")
    integer(contract["dimension"], 1, 4096)
    integer(contract["max_input_tokens"], 4, 8192)
    if contract["pooling"] not in ("attention_mask_mean_float64", "last_nonpadding_float32") or (contract["normalization"], contract["dtype"], contract["distance"]) != ("l2", "float32", "cosine"):
        fail("Unsupported embedding pipeline")
    keys(contract["preprocessing"], {"adapter", "unicode", "special_tokens", "padding", "token_type_ids"})
    prep=contract['preprocessing']
    if prep['adapter']=='bert_mean_l2_v1':
        if prep != {"adapter": "bert_mean_l2_v1", "unicode": "tokenizer_json", "special_tokens": True, "padding": "batch_longest_right", "token_type_ids": "zeros"} or contract['pooling']!='attention_mask_mean_float64':
            fail("Unsupported BERT preprocessing")
    elif prep['adapter']=='decoder_last_l2_v1':
        if prep['unicode']!='tokenizer_json' or prep['special_tokens'] is not True or prep['padding'] not in ('batch_longest_right','batch_longest_left') or prep['token_type_ids']!='omit' or contract['pooling']!='last_nonpadding_float32':
            fail("Unsupported decoder preprocessing")
    else:fail("Unsupported preprocessing adapter")
    keys(contract["purposes"], {"query", "document"})
    for purpose in ("query", "document"):
        spec = contract["purposes"][purpose]
        keys(spec, {"prefix", "suffix", "overflow"})
        if any(not isinstance(spec[k], str) or len(spec[k].encode()) > 4096 for k in ("prefix", "suffix")):
            fail("Invalid purpose template")
        if spec["overflow"] != ("truncate_right" if purpose == "query" else "reject"):
            fail("Unsupported purpose truncation policy")
    keys(contract["tokenizer"], {"files", "max_length_source", "padding_token", "padding_id"})
    tokenizer_files=set(contract['tokenizer']['files'])
    if not {'tokenizer.json','tokenizer_config.json','config.json'} <= tokenizer_files or tokenizer_files-{'tokenizer.json','tokenizer_config.json','config.json','special_tokens_map.json'}:
        fail("Tokenizer artifact list incomplete")
    if prep['adapter']=='bert_mean_l2_v1' and 'special_tokens_map.json' not in tokenizer_files:
        fail("Legacy special tokens are required")
    for name, sha in contract.get("tokenizer",{}).get("files",{}).items():
        if not HEX.fullmatch(str(sha)):
            fail("Invalid tokenizer digest")
    if contract["tokenizer"]["max_length_source"] != ("min(model_max_length,max_length)" if prep['adapter']=='bert_mean_l2_v1' else 'profile_limit'):
        fail("Unsupported tokenizer length semantics")
    if prep['adapter']=='bert_mean_l2_v1':
        if contract["tokenizer"]["padding_token"] != "[PAD]" or contract["tokenizer"]["padding_id"] != 0:
            fail("Unsupported padding tokens")
    else:
        integer(contract['tokenizer']['padding_id'],0,1000000)
        if not isinstance(contract['tokenizer']['padding_token'],str) or not 1<=len(contract['tokenizer']['padding_token'])<=128:
            fail("Invalid padding token")
    keys(contract["reference"], {"version", "path", "sha256", "max_absolute_error", "minimum_cosine", "norm_tolerance", "retrieval_top_k", "minimum_top_k_overlap"})
    ref = contract["reference"]
    if ref["version"] != 1 or not HEX.fullmatch(str(ref["sha256"])):
        fail("Invalid reference identity")
    safe_relative(ref["path"])
    for field in ("max_absolute_error", "minimum_cosine", "norm_tolerance", "minimum_top_k_overlap"):
        if type(ref[field]) not in {int, float} or not math.isfinite(ref[field]):
            fail("Invalid compatibility tolerance")
    if not 0 < ref["max_absolute_error"] <= .001 or not .999 <= ref["minimum_cosine"] <= 1 or not 0 < ref["norm_tolerance"] <= .001 or not .9 <= ref["minimum_top_k_overlap"] <= 1:
        fail("Compatibility tolerances are too permissive")
    integer(ref["retrieval_top_k"], 1, 32)


def validate_entry(entry):
    extras = set(entry) & {"performance", "device_memory_bytes", "execution_state"}
    keys(entry, ENTRY_KEYS | extras)
    if "execution_state" in entry and entry["execution_state"] not in ("APPROVED","REVOKED"):fail("Invalid execution state")
    measured_extras=extras-{ "execution_state" }
    if measured_extras:
        if measured_extras != {"performance", "device_memory_bytes"}:
            fail("Execution measurements and device budget must be paired")
        integer(entry['device_memory_bytes'], 0, 2**40)
        perf = entry['performance']
        keys(perf, {'execution_id', 'load_ms', 'interactive_p95_ms', 'background_p95_ms', 'samples'} | ({'shapes'} if 'shapes' in perf else set()))
        if 'shapes' in perf:
            if not isinstance(perf['shapes'],list) or len(perf['shapes'])>32:fail('Invalid shape measurements')
            for row in perf['shapes']:
                keys(row,{'batch','tokens','p95_ms','samples'})
                integer(row['batch'],1,32);integer(row['tokens'],1,8192);integer(row['samples'],5,10000)
                if type(row['p95_ms']) not in (int,float) or not math.isfinite(row['p95_ms']) or not 0<row['p95_ms']<=3600000:fail('Invalid shape latency')
        if perf['execution_id'] != digest('execution', entry['execution']):
            fail("Measurement belongs to a different execution")
        integer(perf['samples'], 5, 10000)
        for k in ('load_ms', 'interactive_p95_ms', 'background_p95_ms'):
            if type(perf[k]) not in (int, float) or not math.isfinite(perf[k]) or not 0 < perf[k] <= 3600000:
                fail("Invalid execution measurement")
    for field in ("profile_id", "bundle_id"):
        identifier(entry[field])
    if entry["state"] not in {"STAGED", "VALIDATING", "APPROVED", "REVOKED", "FAILED"}:
        fail("Invalid registry state")
    if not isinstance(entry["model_name"], str) or not 1 <= len(entry["model_name"]) <= 128:
        fail("Invalid model name")
    if not isinstance(entry["bundle_path"], str) or not Path(entry["bundle_path"]).is_absolute():
        fail("Bundle path must be absolute")
    integer(entry["resident_memory_bytes"], 64 * 1024**2, 2**40)
    integer(entry["load_memory_bytes"], entry["resident_memory_bytes"], 2**40)
    validate_contract(entry["contract"])
    if entry["profile_id"] != digest("semantic-profile", entry["contract"]):
        fail("Semantic profile digest mismatch")
    manifest = entry["bundle_manifest"]
    keys(manifest, {"version", "files", "provenance", "graph"})
    if manifest["version"] != 1:
        fail("Unsupported manifest")
    if not isinstance(manifest["files"], list) or not 1 <= len(manifest["files"]) <= 256:
        fail("Invalid artifact count")
    names = set()
    for record in manifest["files"]:
        keys(record, {"path", "sha256", "size"})
        safe_relative(record["path"])
        if record["path"] in names or not HEX.fullmatch(str(record["sha256"])):
            fail("Duplicate or invalid artifact digest")
        names.add(record["path"])
        integer(record["size"], 0, 16 * 1024**3)
    if [f["path"] for f in manifest["files"]] != sorted(names):
        fail("Artifact manifest must be canonically ordered")
    keys(manifest["provenance"], {"source", "revision", "license", "imported_from"})
    if not all(isinstance(v, str) and 0 < len(v) < 2048 for v in manifest["provenance"].values()):
        fail("Provenance and license are required")
    graph = manifest["graph"]
    keys(graph, {"path", "inputs", "outputs", "allowed_domains", "external_data"})
    safe_relative(graph["path"])
    if graph["path"] not in names or graph["allowed_domains"] != [""]:
        fail("Custom operator domains are not permitted")
    tensor_task=entry['contract']['task']=='onnx_tensor'
    supported_inputs=([['input_ids','attention_mask','token_type_ids']] if not tensor_task and entry['contract']['preprocessing']['adapter']=='bert_mean_l2_v1' else [['input_ids','attention_mask'],['input_ids','attention_mask','position_ids']])
    if tensor_task:
        if set(graph['inputs']) != set(entry['contract']['inputs']) or set(graph['outputs']) != set(entry['contract']['outputs']):fail('Tensor graph names differ from contract')
    elif graph['inputs'] not in supported_inputs or graph['outputs'] != ['last_hidden_state']:
        fail("Unsupported graph input/output contract")
    if not isinstance(graph["external_data"], list):
        fail("Invalid external tensor list")
    for path in graph["external_data"]:
        safe_relative(path)
        if path not in names:
            fail("Unlisted external tensor data")
    if entry["bundle_id"] != digest("bundle", manifest):
        fail("Bundle digest mismatch")
    keys(entry["execution"], EXECUTION_KEYS | ({"cpu_graph_fallback"} if entry["execution"].get("version") == 2 else set()))
    execution = entry["execution"]
    if execution['version'] not in (1, 2) or execution['precision'] != ('fp16' if execution['provider']=='OpenVINOExecutionProvider' else 'fp32') or execution['graph_optimization'] != ('ORT_DISABLE_ALL' if execution['provider']=='OpenVINOExecutionProvider' else 'ORT_ENABLE_ALL') or execution['intra_op_threads'] != 2 or execution['inter_op_threads'] != 1:
        fail("Unsupported execution settings")
    if execution['version']==2 and execution['cpu_graph_fallback'] not in ('deny','allow'):
        fail('Invalid graph fallback policy')
    if execution['provider'] == 'CPUExecutionProvider':
        if execution['provider_options'] != {} or execution['device']['type'] != 'cpu':
            fail("Invalid CPU execution")
    elif execution['provider'] == 'CUDAExecutionProvider' and execution['version'] == 2:
        options = execution['provider_options']
        keys(options, {'device_id', 'gpu_mem_limit', 'use_tf32', 'do_copy_in_default_stream'})
        integer(options['device_id'], 0, 15)
        integer(options['gpu_mem_limit'], 64*1024**2, 2**40)
        if options['use_tf32'] != 0 or options['do_copy_in_default_stream'] != 1 or execution['device']['type'] != 'gpu':
            fail("Unsupported CUDA options")
        if entry.get('device_memory_bytes', 0) < options['gpu_mem_limit']:
            fail("Device reservation must cover the provider arena")
    elif execution['version']==2 and execution['provider']=='OpenVINOExecutionProvider':
        keys(execution['provider_options'], {'device_type','load_config'})
        if execution['provider_options'] != {'device_type':'NPU','load_config':'{"NPU":{"INFERENCE_PRECISION_HINT":"f16"}}'} or execution['device']['type']!='npu':fail('Unsupported NPU options')
        if entry.get('device_memory_bytes',0)<=0:fail('NPU requires a device reservation')
    else:
        fail("Unimplemented execution provider")
    if execution["bundle_id"] != entry["bundle_id"]:
        fail("Execution bundle identity mismatch")
    keys(execution["runtime"], {"onnxruntime", "numpy", "tokenizers", "native_libraries"})
    keys(execution["device"], {"type", "architecture", "model", "driver", "firmware"} | ({'id'} if execution['version'] == 2 else set()))
    if execution['version'] == 2 and (not isinstance(execution['device']['id'], str) or not 1 <= len(execution['device']['id']) <= 128):
        fail("Invalid physical device identity")
    if execution["device"]["firmware"] != "unavailable" or not HEX.fullmatch(str(execution["adapter_sha256"])):
        fail("Invalid execution device or adapter")
    expected_shapes = ({'inputs':entry['contract']['inputs'],'outputs':entry['contract']['outputs']} if tensor_task else {"batch_max":32,"tokens_max":entry['contract']['max_input_tokens'],"dimension":entry['contract']['dimension']})
    if execution['shape_constraints'] != expected_shapes:fail('Execution shape contract mismatch')
    if execution["compile_cache_key"] != "disabled":
        fail("Compile caches are not enabled for this backend")
    cert = entry["certificate"]
    keys(cert, CERT_KEYS)
    if cert["version"] != 1 or cert["profile_id"] != entry["profile_id"] or cert["bundle_id"] != entry["bundle_id"] or cert["execution_id"] != digest("execution", execution) or cert["fixtures_sha256"] != entry["contract"]["reference"]["sha256"]:
        fail("Compatibility certificate identity mismatch")
    keys(cert["evidence"], {"maximum_absolute_error", "minimum_cosine", "maximum_norm_error", "minimum_top_k_overlap", "fixture_count", "engine"})
    evidence, tolerance = cert["evidence"], entry["contract"]["reference"]
    integer(evidence["fixture_count"], 8, 256)
    if cert["status"] != "PASS" or evidence["engine"] not in {"direct_onnx_against_fastembed_0.7.4","direct_onnx_against_transformers_5.5.0","direct_onnx_against_numpy"}:
        fail("Compatibility is not certified")
    for field in ("maximum_absolute_error", "minimum_cosine", "maximum_norm_error", "minimum_top_k_overlap"):
        if type(evidence[field]) not in {int, float} or not math.isfinite(evidence[field]):
            fail("Invalid compatibility evidence")
    if not (0 <= evidence["maximum_absolute_error"] <= tolerance["max_absolute_error"] and evidence["minimum_cosine"] >= tolerance["minimum_cosine"] and 0 <= evidence["maximum_norm_error"] <= tolerance["norm_tolerance"] and evidence["minimum_top_k_overlap"] >= tolerance["minimum_top_k_overlap"]):
        fail("Compatibility evidence failed")


class Registry:
    def __init__(self, path, production=False):
        self.path, self.production = Path(path).absolute(), production
        self._isolated_worker = isolated_worker_context() if production else False
        checked_path(self.path, production, isolated_worker=self._isolated_worker)
        try:
            if self.path.stat().st_size > 4 * 1024**2:
                fail("Registry exceeds size limit")
            doc = strict_json(self.path.read_bytes())
        except OSError:
            fail("Registry unavailable")
        keys(doc, {"version", "revision", "profiles"} | ({"executions"} if doc.get("version") == 2 else set()))
        if doc["version"] not in (1, 2):
            fail("Unsupported registry version")
        integer(doc["revision"])
        if not isinstance(doc["profiles"], list) or len(doc["profiles"]) > 64:
            fail("Too many registered profiles")
        self.version = doc["version"]
        self.revision, self.profiles = doc["revision"], {}
        self.names = {}
        for entry in doc["profiles"]:
            validate_entry(entry)
            if entry["profile_id"] in self.profiles:
                fail("Duplicate semantic profile")
            if entry["model_name"] in self.names:fail("Duplicate readable model name")
            self.names[entry["model_name"]] = entry["profile_id"]
            self.profiles[entry["profile_id"]] = entry
            if production and not self._isolated_worker and entry["state"] == "APPROVED":
                verify_host_ownership(entry)

        self.executions = {key: {value['certificate']['execution_id']: value} for key, value in self.profiles.items()}
        alternate = doc.get('executions', [])
        if not isinstance(alternate, list) or len(alternate) > 256:
            fail("Too many execution variants")
        for entry in alternate:
            validate_entry(entry)
            profile, eid = entry['profile_id'], entry['certificate']['execution_id']
            primary = self.profiles.get(profile)
            if primary is None or primary['contract'] != entry['contract'] or primary['model_name'] != entry['model_name']:
                fail("Execution changes logical model semantics")
            if eid in self.executions[profile]:
                fail("Duplicate execution identity")
            self.executions[profile][eid] = entry
            if production and not self._isolated_worker and entry['state'] == 'APPROVED':
                verify_host_ownership(entry)

    def document(self, revision=None):
        primary_ids = {e['certificate']['execution_id'] for e in self.profiles.values()}
        alternate = [e for variants in self.executions.values() for eid,e in variants.items() if eid not in primary_ids]
        doc = {'version':2 if alternate or self.version==2 else 1, 'revision':revision or self.revision, 'profiles':list(self.profiles.values())}
        if doc['version']==2:doc['executions']=alternate
        return doc

    def resolve(self, name):
        profile=self.names.get(name)
        if profile is None:fail('Model name is not registered','PROFILE_NOT_FOUND')
        self.get(profile)
        return profile

    def candidates(self, profile_id):
        self.get(profile_id)  # Profile revocation dominates all variants.
        return [e for e in self.executions[profile_id].values() if e['state'] == 'APPROVED' and e.get('execution_state','APPROVED')=='APPROVED']

    def execution(self, profile_id, execution_id):
        self.get(profile_id)
        entry = self.executions[profile_id].get(execution_id)
        if entry is None or entry['state'] != 'APPROVED' or entry.get('execution_state','APPROVED')!='APPROVED':
            fail("Execution is not approved", "BACKEND_UNAVAILABLE")
        return entry

    def get(self, profile_id):
        if profile_id not in self.profiles:
            fail("Requested profile is not registered", "PROFILE_NOT_FOUND")
        entry = self.profiles[profile_id]
        if entry["state"] == "REVOKED":
            fail("Requested profile has been revoked", "PROFILE_REVOKED")
        if entry["state"] != "APPROVED":
            fail("Requested profile is not approved", "BACKEND_UNAVAILABLE")
        return entry

    def describe(self, profile_id):
        entry = self.get(profile_id)
        return {k: entry[k] for k in ("profile_id", "model_name", "state", "bundle_id", "contract", "resident_memory_bytes", "load_memory_bytes")} | {"execution_id": digest("execution", entry["execution"]), "allowed_purposes": ["run"] if entry["contract"]["task"]=="onnx_tensor" else ["query", "document"], "placement": entry["execution"]["device"]["type"]}

    def verify(self, profile_id, *, inspect_graph=True, execution_id=None):
        entry = self.execution(profile_id, execution_id) if execution_id else self.get(profile_id)
        root = checked_path(entry["bundle_path"], self.production, directory=True, isolated_worker=self._isolated_worker)
        actual = set()
        for base, dirs, files in os.walk(root, followlinks=False):
            for name in dirs:
                checked_path(Path(base) / name, self.production, directory=True, isolated_worker=self._isolated_worker)
            for name in files:
                path = checked_path(Path(base) / name, self.production, isolated_worker=self._isolated_worker)
                actual.add(path.relative_to(root).as_posix())
        manifest = entry["bundle_manifest"]
        expected = {f["path"] for f in manifest["files"]}
        if actual != expected:
            fail("Bundle contains missing or unlisted files")
        listed = {f["path"]: f for f in manifest["files"]}
        for name, item in listed.items():
            path = root / name
            if path.stat().st_size != item["size"] or hash_file(path) != item["sha256"]:
                fail("Approved artifact integrity check failed")
        contract = entry["contract"]
        if listed[manifest["graph"]["path"]]["sha256"] != contract["baseline_graph_sha256"]:
            fail("Baseline graph differs from semantic profile")
        for name, sha in contract.get("tokenizer",{}).get("files",{}).items():
            if name not in listed or listed[name]["sha256"] != sha:
                fail("Tokenizer identity differs from semantic profile")
        ref = contract["reference"]
        if ref["path"] not in listed or listed[ref["path"]]["sha256"] != ref["sha256"]:
            fail("Reference fixture identity mismatch")
        if inspect_graph:
            validate_graph(root, manifest, contract)
        return entry



def verify_host_ownership(entry):
    """Fast host-side stat verification before an isolated worker is launched.

    Native graph parsing and large-byte hashing remain inside the worker.
    """
    root = checked_path(entry["bundle_path"], True, directory=True)
    for base, dirs, files in os.walk(root, followlinks=False):
        for name in dirs:
            checked_path(Path(base) / name, True, directory=True)
        for name in files:
            checked_path(Path(base) / name, True)


def validate_graph(root, manifest, contract=None):
    """Inspect protobuf references before allowing ONNX Runtime to load any model."""
    import onnx
    graph_record = manifest["graph"]
    try:
        model = onnx.load_model(root / graph_record["path"], load_external_data=False)
        if model.functions or model.training_info:
            fail("Custom functions and training graphs are forbidden")
        if any(item.domain not in {"", "ai.onnx"} for item in model.opset_import):
            fail("Custom operator domain is forbidden")
        external = set()
        def walk(message):
            if isinstance(message, onnx.NodeProto) and message.domain not in {"", "ai.onnx"}:
                fail("Custom operator is forbidden")
            if isinstance(message, onnx.TensorProto) and message.data_location == onnx.TensorProto.EXTERNAL:
                records = [(item.key, item.value) for item in message.external_data]
                if len({key for key, _ in records}) != len(records):
                    fail("Duplicate external tensor properties")
                props = dict(records)
                if "location" not in props or set(props) - {"location", "offset", "length", "checksum"}:
                    fail("Unsupported external tensor properties")
                safe_relative(props["location"])
                for number in ("offset", "length"):
                    if number in props and (not props[number].isdigit() or int(props[number]) > 16 * 1024**3):
                        fail("Invalid external tensor extent")
                external.add(props["location"])
            for field, value in message.ListFields():
                if field.message_type:
                    if field.is_repeated:
                        for nested in value:
                            walk(nested)
                    else:
                        walk(value)
        walk(model)
        if external != set(graph_record["external_data"]):
            fail("Unlisted external tensor data")
        if [v.name for v in model.graph.input] != graph_record["inputs"] or [v.name for v in model.graph.output] != graph_record["outputs"]:
            fail("Graph schema differs from manifest")
        if contract and contract['task']=='onnx_tensor':
            types={'float32':onnx.TensorProto.FLOAT,'int64':onnx.TensorProto.INT64}
            for direction,items in [('inputs',model.graph.input),('outputs',model.graph.output)]:
                for item in items:
                    spec=contract[direction][item.name]
                    shape=item.type.tensor_type.shape.dim
                    if item.type.tensor_type.elem_type!=types[spec['dtype']] or len(shape)!=len(spec['shape']):fail('Tensor graph dtype or rank differs from contract')
                    for dim,bound in zip(shape,spec['shape']):
                        lo,hi=(bound,bound) if type(bound) is int else bound
                        if dim.HasField('dim_value') and not lo<=dim.dim_value<=hi:fail('Static graph dimension differs from contract')
        else:
            for item in model.graph.input:
                if item.type.tensor_type.elem_type != onnx.TensorProto.INT64 or len(item.type.tensor_type.shape.dim) != 2:fail('Unsupported graph input shape')
            if model.graph.output[0].type.tensor_type.elem_type != onnx.TensorProto.FLOAT or len(model.graph.output[0].type.tensor_type.shape.dim) != 3:fail('Unsupported graph output shape')
        onnx.checker.check_model(str(root / graph_record["path"]), full_check=True)
    except RegistryError:
        raise
    except Exception:
        fail("Graph validation failed")

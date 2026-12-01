"""Isolated certified ONNX embedding worker. Only framed JSON is written to stdout."""
from __future__ import annotations

import argparse
import os
import platform
import resource
import struct
import sys
import time
import threading
import queue
from pathlib import Path

for _key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "DO_NOT_TRACK"):
    os.environ[_key] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from .registry import Registry, RegistryError, canonical, digest, fail, hash_file, strict_json

MAX_FRAME = 256 * 1024
MAX_RESPONSE = 4 * 1024 * 1024


def execution_record(contract, bundle_id, target=None):
    import numpy as np
    import onnxruntime as ort
    packages = [np, ort]
    tokenizer_version = "unused"
    if contract["task"] != "onnx_tensor":
        import tokenizers
        packages.append(tokenizers)
        tokenizer_version = tokenizers.__version__
    libraries = {}
    for package in packages:
        package_root = Path(package.__file__).parent
        for path in sorted(package_root.rglob("*.so")):
            libraries[package.__name__ + "/" + path.relative_to(package_root).as_posix()] = hash_file(path)
    for name in ("backends.py","tensors.py"):
        libraries["broker/"+name]=hash_file(Path(__file__).with_name(name))
    model = "unavailable"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    record = {
        "version": 1, "bundle_id": bundle_id,
        "runtime": {"onnxruntime": ort.__version__, "numpy": np.__version__, "tokenizers": tokenizer_version, "native_libraries": libraries},
        "provider": "CPUExecutionProvider", "provider_options": {},
        "device": {"type": "cpu", "architecture": platform.machine(), "model": model, "driver": "userspace", "firmware": "unavailable"},
        "precision": "fp32", "graph_optimization": "ORT_ENABLE_ALL", "intra_op_threads": 2, "inter_op_threads": 1,
        "shape_constraints": ({"inputs":contract["inputs"],"outputs":contract["outputs"]} if contract["task"]=="onnx_tensor" else {"batch_max": 32, "tokens_max": contract["max_input_tokens"], "dimension": contract["dimension"]}),
        "adapter_sha256": hash_file(Path(__file__)), "compile_cache_key": "disabled",
    }

    if target and target.get('version') == 2:
        from .hardware import discover
        record['version'] = 2
        record['cpu_graph_fallback'] = target.get('cpu_graph_fallback','deny')
        provider = target['provider']
        if provider not in ort.get_available_providers():
            fail("Certified provider is not installed", "BACKEND_UNAVAILABLE")
        record['device']['id'] = 'cpu'
        if provider == 'CUDAExecutionProvider':
            devices = [d for d in discover() if d.accessible and d.provider == provider and d.id == target['device']['id']]
            if len(devices) != 1:
                fail("Certified CUDA device is unavailable", "BACKEND_UNAVAILABLE")
            device = devices[0]
            record['provider'] = provider
            record['provider_options'] = dict(target['provider_options'])
            record['provider_options']['device_id'] = device.index
            record['device'] = {'id': device.id, 'type': 'gpu', 'architecture': platform.machine(),
                                'model': device.model, 'driver': device.driver, 'firmware': 'unavailable'}
            # Bind the operator-installed CUDA dependencies and driver bytes,
            # not merely an ORT package version or a mutable SONAME.
            import importlib.util
            spec = importlib.util.find_spec('nvidia')
            for base in (spec.submodule_search_locations or []) if spec else []:
                for path in sorted(Path(base).rglob('*.so*')):
                    if path.is_file():
                        libraries['nvidia/' + path.relative_to(base).as_posix()] = hash_file(path)
            for path in sorted(Path('/usr/lib/x86_64-linux-gnu').glob('libcuda.so.*')):
                if path.is_file():
                    libraries['driver/' + path.name] = hash_file(path)
        if provider=='OpenVINOExecutionProvider':
            devices=[d for d in discover() if d.accessible and d.provider==provider and d.id==target['device']['id']]
            if len(devices)!=1:fail('Certified NPU is unavailable','BACKEND_UNAVAILABLE')
            device=devices[0]
            record.update(provider=provider,provider_options=dict(target['provider_options']),precision='fp16',graph_optimization='ORT_DISABLE_ALL')
            record['device']={'id':device.id,'type':'npu','architecture':platform.machine(),'model':device.model,'driver':device.driver,'firmware':'unavailable'}
        for name in ('hardware.py','backends.py','tensors.py'):
            libraries['broker/'+name] = hash_file(Path(__file__).with_name(name))
    return record


class Pipeline:
    """Fixed declarative BERT mean-pooling adapter; no caller-selected code."""
    def __init__(self, entry, verify_execution=True):
        import numpy as np
        import onnxruntime as ort
        self.np, self.entry, self.contract = np, entry, entry["contract"]
        self.root = Path(entry["bundle_path"])
        self.execution = execution_record(self.contract, entry["bundle_id"], entry.get("execution"))
        self.execution_id = digest("execution", self.execution)
        if verify_execution and self.execution != entry["execution"]:
            fail("Runtime or device changed; operator certification is required")
        from .backends import backend_for
        self.backend = backend_for(self.execution)(entry)
        self.session = self.backend.session
        self.effective_placement = self.backend.placement
        self.run_options = None
        if self.contract['task']=='onnx_tensor':return
        from tokenizers import AddedToken, Tokenizer
        config = strict_json((self.root / "config.json").read_bytes())
        tokenizer_config = strict_json((self.root / "tokenizer_config.json").read_bytes())
        lengths = [tokenizer_config[k] for k in ("model_max_length", "max_length") if k in tokenizer_config]
        if self.contract['preprocessing']['adapter']=='bert_mean_l2_v1' and (not lengths or min(lengths) != self.contract["max_input_tokens"]):
            fail("Tokenizer maximum length differs from profile")
        self.tokenizer = Tokenizer.from_file(str(self.root / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=self.contract["max_input_tokens"], direction="right", strategy="longest_first", stride=0)
        padding='left' if self.contract['preprocessing']['padding']=='batch_longest_left' else 'right'
        self.tokenizer.enable_padding(direction=padding,pad_id=self.contract['tokenizer']['padding_id'],pad_token=self.contract['tokenizer']['padding_token'])
        special = strict_json((self.root / "special_tokens_map.json").read_bytes()) if 'special_tokens_map.json' in self.contract['tokenizer']['files'] else {}
        for token in special.values():
            self.tokenizer.add_special_tokens([token if isinstance(token, str) else AddedToken(**token)])
        self.counter = Tokenizer.from_str(self.tokenizer.to_str())
        self.counter.no_truncation()
        self.counter.no_padding()

    def receipt(self):
        if self.contract["task"]=="onnx_tensor":return {"profile_id":self.entry["profile_id"],"bundle_id":self.entry["bundle_id"],"execution_id":self.execution_id,"task":"onnx_tensor"}
        return {"profile_id": self.entry["profile_id"], "bundle_id": self.entry["bundle_id"], "execution_id": self.execution_id, "dimension": self.contract["dimension"], "dtype": self.contract["dtype"], "normalization": self.contract["normalization"]}

    def embed(self, texts, purpose):
        np = self.np
        if self.contract["task"]!="text_embedding":fail("Model is not an embedding task","PROFILE_MISMATCH")
        if purpose not in {"query", "document"}:
            fail("Unsupported embedding purpose", "PROTOCOL_ERROR")
        maximum = 8 if purpose == "query" else 32
        if not isinstance(texts, list) or not 1 <= len(texts) <= maximum:
            fail("Invalid batch cardinality", "INPUT_TOO_LARGE")
        sizes = []
        for text in texts:
            if not isinstance(text, str) or not text.strip():
                fail("Empty text is not an embedding input", "PROTOCOL_ERROR")
            try:
                sizes.append(len(text.encode("utf-8", errors="strict")))
            except UnicodeError:
                fail("Text must be valid UTF-8", "PROTOCOL_ERROR")
        if max(sizes) > 65536 or sum(sizes) > 256 * 1024:
            fail("Text bytes exceed the embedding limit", "INPUT_TOO_LARGE")
        spec = self.contract["purposes"][purpose]
        prepared = [spec["prefix"] + text + spec["suffix"] for text in texts]
        full_counts = [len(e.ids) for e in self.counter.encode_batch(prepared, add_special_tokens=True)]
        if sum(full_counts) > 8192:
            fail("Batch exceeds aggregate token limit", "TOKEN_LIMIT")
        limit = self.contract["max_input_tokens"]
        if spec["overflow"] == "reject" and any(count > limit for count in full_counts):
            fail("Document exceeds profile token limit; rechunk upstream", "TOKEN_LIMIT")
        encoded = self.tokenizer.encode_batch(prepared, add_special_tokens=True)
        masks = np.asarray([e.attention_mask for e in encoded], dtype=np.int64)
        ids = np.asarray([e.ids for e in encoded], dtype=np.int64)
        used_counts = [int(sum(e.attention_mask)) for e in encoded]
        inputs = {'input_ids':ids,'attention_mask':masks}
        graph_inputs=self.entry['bundle_manifest']['graph']['inputs']
        if 'token_type_ids' in graph_inputs:inputs['token_type_ids']=np.zeros_like(ids,dtype=np.int64)
        if 'position_ids' in graph_inputs:inputs['position_ids']=np.maximum(np.cumsum(masks,axis=1)-1,0).astype(np.int64)
        outputs = self.backend.run(["last_hidden_state"], inputs, self.run_options)[0]
        if outputs.shape != (len(texts), ids.shape[1], self.contract["dimension"]):
            fail("Runtime produced an unexpected tensor shape", "WORKER_FAILED")
        if self.contract['pooling']=='last_nonpadding_float32':
            positions=np.max(np.where(masks!=0,np.arange(ids.shape[1])[None,:],-1),axis=1)
            pooled=outputs[np.arange(len(texts)),positions].astype(np.float32)
        else:
            expanded = np.expand_dims(masks, axis=-1).astype(np.int64)
            expanded = np.tile(expanded, (1, 1, outputs.shape[-1]))
            pooled = np.sum(outputs * expanded, axis=1) / np.maximum(np.sum(expanded, axis=1), 1e-9)
        vectors = (pooled / np.maximum(np.linalg.norm(pooled, ord=2, axis=1, keepdims=True), 1e-12)).astype(np.float32)
        if not np.isfinite(vectors).all() or np.max(np.abs(np.linalg.norm(vectors, axis=1) - 1)) > self.contract["reference"]["norm_tolerance"]:
            fail("Runtime produced invalid embedding values", "WORKER_FAILED")
        return self.receipt() | {"purpose": purpose, "vectors": vectors.tolist(), "token_counts": used_counts, "truncated_tokens": [max(0, count - used) for count, used in zip(full_counts, used_counts)]}

    def run(self, tensors):
        from .tensors import validate_tensors, from_array
        if self.contract['task']!='onnx_tensor':fail('Generic run cannot bypass embedding preprocessing','PROFILE_MISMATCH')
        validate_tensors(tensors,self.contract['inputs'])
        inputs={k:self.np.asarray(v['values'],dtype=v['dtype']).reshape(v['shape']) for k,v in tensors.items()}
        names=list(self.contract['outputs'])
        values=self.backend.run(names,inputs,self.run_options)
        outputs={name:from_array(value) for name,value in zip(names,values)}
        validate_tensors(outputs,self.contract['outputs'])
        return self.receipt() | {'outputs':outputs}

    def compatibility(self, fixture):
        np = self.np
        if self.contract['task']=='onnx_tensor':
            if set(fixture)!={'version','baseline','cases'} or fixture['version']!=1 or not 8<=len(fixture['cases'])<=256:fail('Invalid tensor reference fixtures')
            from .tensors import validate_tensors
            error=0.0
            for case in fixture['cases']:
                if set(case)!={'inputs','outputs'}:fail('Invalid tensor case')
                validate_tensors(case['outputs'],self.contract['outputs'])
                actual=self.run(case['inputs'])['outputs']
                for name,expected in case['outputs'].items():
                    if actual[name]['shape']!=expected['shape']:fail('Reference output shape mismatch')
                    delta=np.max(np.abs(np.asarray(actual[name]['values'],dtype=np.float64)-np.asarray(expected['values'],dtype=np.float64)))
                    error=max(error,float(delta))
            if error>self.contract['reference']['max_absolute_error']:fail('Tensor reference comparison failed')
            return {'maximum_absolute_error':error,'minimum_cosine':1.0,'maximum_norm_error':0.0,'minimum_top_k_overlap':1.0,'fixture_count':len(fixture['cases']),'engine':'direct_onnx_against_numpy'}
        if set(fixture) != {"version", "baseline", "texts", "vectors", "retrieval"} or fixture["version"] != 1:
            fail("Unsupported reference fixtures")
        texts, expected = fixture["texts"], np.asarray(fixture["vectors"], dtype=np.float64)
        if not isinstance(texts, list) or not 8 <= len(texts) <= 256 or expected.shape != (len(texts), self.contract["dimension"]) or not np.isfinite(expected).all():
            fail("Invalid reference vectors")
        actual = np.asarray([v for offset in range(0, len(texts), 8) for v in self.embed(texts[offset:offset + 8], "query")["vectors"]], dtype=np.float64)
        cosines = np.sum(actual * expected, axis=1) / (np.linalg.norm(actual, axis=1) * np.linalg.norm(expected, axis=1))
        retrieval = fixture["retrieval"]
        if set(retrieval) != {"documents", "queries", "expected_top_k"} or not 1 <= len(retrieval["documents"]) <= 32 or not 1 <= len(retrieval["queries"]) <= 8:
            fail("Invalid retrieval fixtures")
        docs = np.asarray(self.embed(retrieval["documents"], "document")["vectors"])
        queries = np.asarray(self.embed(retrieval["queries"], "query")["vectors"])
        k = self.contract["reference"]["retrieval_top_k"]
        ranked = np.argsort(-(queries @ docs.T), axis=1)[:, :k]
        expected_top = retrieval["expected_top_k"]
        if len(expected_top) != len(queries) or any(len(row) != k for row in expected_top):
            fail("Invalid reference rankings")
        overlap = min(len(set(a) & set(b)) / k for a, b in zip(ranked.tolist(), expected_top))
        result = {"maximum_absolute_error": float(np.max(np.abs(actual - expected))), "minimum_cosine": float(np.min(cosines)), "maximum_norm_error": float(np.max(np.abs(np.linalg.norm(actual, axis=1) - 1))), "minimum_top_k_overlap": overlap, "fixture_count": len(texts), "engine": "direct_onnx_against_transformers_5.5.0" if fixture.get("baseline",{}).get("transformers")=="5.5.0" else "direct_onnx_against_fastembed_0.7.4"}
        limits = self.contract["reference"]
        if result["maximum_absolute_error"] > limits["max_absolute_error"] or result["minimum_cosine"] < limits["minimum_cosine"] or result["maximum_norm_error"] > limits["norm_tolerance"] or overlap < limits["minimum_top_k_overlap"]:
            fail("Runtime failed reference compatibility tests")
        return result


def read_frame(stream):
    header = stream.read(4)
    if not header:
        return None
    if len(header) != 4:
        fail("Incomplete worker frame", "PROTOCOL_ERROR")
    length = struct.unpack(">I", header)[0]
    if not 1 <= length <= MAX_FRAME:
        fail("Worker frame exceeds byte limit", "INPUT_TOO_LARGE")
    payload = stream.read(length)
    if len(payload) != length:
        fail("Incomplete worker frame", "PROTOCOL_ERROR")
    return strict_json(payload)


def write_frame(value):
    raw = canonical(value)
    if len(raw) > MAX_RESPONSE:
        fail("Worker response exceeds byte limit", "RESOURCE_EXHAUSTED")
    sys.stdout.buffer.write(struct.pack(">I", len(raw)) + raw)
    sys.stdout.buffer.flush()


def error_response(request_id, exc):
    if not isinstance(exc, RegistryError) and not hasattr(exc,"code"):
        exc = RegistryError("WORKER_FAILED", "Inference worker failed", True)
    return {"id": request_id, "ok": False, "error": {"code": exc.code, "message": exc.message, "retryable": exc.retryable}}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--production", action="store_true")
    parser.add_argument("--execution-id")
    args = parser.parse_args(argv)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        registry = Registry(args.registry, production=args.production)
        entry = registry.verify(args.profile, execution_id=args.execution_id)
        pipeline = Pipeline(entry)
        fixture = strict_json((pipeline.root / entry["contract"]["reference"]["path"]).read_bytes())
        evidence = pipeline.compatibility(fixture)
        pipeline.effective_placement = pipeline.backend.verify_placement()
        write_frame({"type": "ready", "effective_placement": pipeline.effective_placement, "compatibility":evidence} | pipeline.receipt())
    except Exception as exc:
        write_frame({"type": "failed"} | error_response(None, exc))
        return 1
    # A separate framed-control reader can request ORT termination while the
    # main thread is inside native inference. No signal is sent to unrelated
    # processes or to Bubblewrap's monitor.
    pending = queue.Queue(maxsize=1)
    control_lock = threading.Lock()
    active = {}
    def control_reader():
        try:
            while True:
                message = read_frame(sys.stdin.buffer)
                if message is None:
                    pending.put(None)
                    return
                if isinstance(message, dict) and set(message) == {'cancel'}:
                    with control_lock:
                        state=active.get(message['cancel'])
                        if state:
                            state['cancelled']=True
                            pipeline.backend.cancel(state['options'])
                    continue
                if not isinstance(message,dict) or set(message) not in ({'id','texts','purpose'},{'id','tensors'}) or not isinstance(message['id'],str) or not 1<=len(message['id'])<=128:
                    fail('Invalid worker request envelope','PROTOCOL_ERROR')
                with control_lock:
                    if message['id'] in active or len(active)>=2:fail('Worker pipeline limit exceeded','PROTOCOL_ERROR')
                    active[message['id']]={'options':pipeline.backend.new_run(),'cancelled':False}
                pending.put(message)
        except Exception as exc:
            with control_lock:
                for state in active.values():pipeline.backend.cancel(state['options'])
            pending.put(exc)
    threading.Thread(target=control_reader,daemon=True).start()
    while True:
        request=pending.get()
        if request is None:return 0
        if isinstance(request,Exception):
            write_frame(error_response(None,request));return 1
        with control_lock:pipeline.run_options=active[request['id']]['options']
        try:
            result=pipeline.run(request['tensors']) if 'tensors' in request else pipeline.embed(request['texts'],request['purpose'])
            with control_lock:state=active.pop(request['id'])
            if state['cancelled']:write_frame(error_response(request['id'],RegistryError('CANCELLED','Runtime cancellation completed')))
            else:write_frame({'id':request['id'],'ok':True,'data':result})
        except Exception as exc:
            with control_lock:state=active.pop(request['id'])
            if state['cancelled']:exc=RegistryError('CANCELLED','Runtime cancellation completed')
            write_frame(error_response(request['id'],exc))



if __name__ == "__main__":
    raise SystemExit(main())

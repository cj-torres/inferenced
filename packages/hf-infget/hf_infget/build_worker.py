"""Offline ONNX build worker, executed by a separately provisioned Python environment."""
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys


def external_paths(graph, root):
    import onnx
    from onnx.external_data_helper import _get_all_tensors, uses_external_data

    model = onnx.load(str(graph), load_external_data=False)
    data_paths = set()
    for tensor in _get_all_tensors(model):
        if not uses_external_data(tensor):
            continue
        fields = {item.key: item.value for item in tensor.external_data}
        relative = Path(fields["location"])
        external = graph.parent / relative
        if relative.is_absolute() or ".." in relative.parts or not external.resolve().is_relative_to(root):
            raise ValueError("Graph references nonlocal external data")
        data_paths.add(external)
    return data_paths


def check_graph(graph, root, checked_weights, *, smoke=False):
    import onnx
    import onnxruntime as ort

    data_paths = external_paths(graph, root)
    if any(not path.is_file() for path in data_paths):
        raise ValueError("Graph references missing external data")
    onnx.checker.check_model(str(graph))
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 2
    settings.inter_op_num_threads = 1
    session = ort.InferenceSession(str(graph), settings, providers=["CPUExecutionProvider"])
    def fields(values):
        return [{"name": p.name, "type": p.type, "shape": p.shape} for p in values]
    with graph.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    external_files = {}
    for path in sorted(data_paths):
        name = str(path.relative_to(root))
        if name not in checked_weights:
            with path.open("rb") as stream:
                checked_weights[name] = {"size": path.stat().st_size,
                                         "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
        external_files[name] = checked_weights[name]
    graph_record = {"sha256": checksum, "external_data": external_files,
                    "inputs": fields(session.get_inputs()), "outputs": fields(session.get_outputs())}
    if smoke:
        graph_record["synthetic_run"] = smoke_run(session)
    return graph_record


def smoke_run(session):
    import math
    import numpy as np

    dtypes = {"tensor(int64)": "int64", "tensor(int32)": "int32", "tensor(float)": "float32",
              "tensor(float16)": "float16", "tensor(bool)": "bool"}
    supported = {"input_ids", "attention_mask", "token_type_ids", "position_ids", "pixel_values",
                 "input_values", "input_features", "decoder_input_ids", "decoder_attention_mask"}
    symbols = {"batch": 1, "batch_size": 1, "sequence": 8, "sequence_length": 8, "seq_len": 8,
               "encoder_sequence_length": 8, "decoder_sequence_length": 8}
    nodes = session.get_inputs()
    length = 8000 if any(node.name == "input_values" for node in nodes) else 8
    resolved = dict(symbols, sequence=length, sequence_length=length, seq_len=length,
                    input_sequence_length=length)
    if any(node.name == "input_features" for node in nodes):
        resolved.update(nb_max_frames=3000, feature_size=80)
    feed = {}
    for node in nodes:
        if node.name not in supported or node.type not in dtypes or not node.shape:
            return {"status": "unsupported_signature"}
        shape = [dim if type(dim) is int else resolved.get(dim, 0) for dim in node.shape]
        if not all(dim > 0 for dim in shape) or math.prod(shape) > 1048576:
            return {"status": "unsupported_shape"}
        fill = 1 if node.name.endswith("attention_mask") else 0
        feed[node.name] = np.full(shape, fill, dtype=dtypes[node.type])
    if not feed:
        return {"status": "unsupported_signature"}
    try:
        values = session.run(None, feed)
        if not all(isinstance(array, np.ndarray) and array.size > 0 and np.isfinite(array).all() for array in values):
            return {"status": "nonfinite_or_empty_output"}
    except Exception as error:
        return {"status": "cpu_run_failed", "error_type": type(error).__name__}
    return {"status": "passed", "inputs": {name: list(value.shape) for name, value in feed.items()},
            "outputs": {node.name: list(value.shape) for node, value in zip(session.get_outputs(), values, strict=True)}}


def main(method, task, names):
    root = Path("/output")
    if method in ("inspect-onnx", "transformers-forward", "published-onnx"):
        import resource

        _, hard = resource.getrlimit(resource.RLIMIT_AS)
        cap = 12 * 1024**3
        if hard != resource.RLIM_INFINITY:
            cap = min(cap, hard)
        resource.setrlimit(resource.RLIMIT_AS, (cap, hard))
    if method == "inspect-onnx":
        source = Path("/source")
        sidecars = {path.relative_to(source).as_posix() for name in names
                    for path in external_paths(source / name, source)}
        (root / "sidecars.json").write_text(json.dumps(sorted(sidecars)))
        return
    versions = {name: version(name) for name in ("onnx", "onnxruntime")}
    reference = {}
    # The parent binds only the release's selected implementation here. Model
    # files never select or supply the Python code executed by the worker.
    if Path("/recipe.py").is_file():
        import runpy
        arguments = {"family": task, "architecture": names[0]} if method == "transformers-forward" else {}
        reference = runpy.run_path("/recipe.py")["build"](Path("/source"), root, **arguments)
        graphs = sorted(root.rglob("*.onnx"))
    elif method == "optimum-onnx":
        from optimum.exporters.onnx import main_export
        versions.update({name: version(name) for name in ("optimum-onnx", "transformers", "torch")})
        if versions["optimum-onnx"] != "0.1.0":
            raise RuntimeError("This build catalog uses optimum-onnx 0.1.0")
        main_export("/source", root, task=task, device="cpu", local_files_only=True,
                    trust_remote_code=False, library_name="transformers", do_validation=True,
                    no_post_process=task == "text-generation")
        graphs = sorted(root.rglob("*.onnx"))
    elif method in ("upstream-onnx", "published-onnx"):
        graphs = [root / name for name in names]
    else:
        raise ValueError("Unknown build method")
    if not graphs:
        raise ValueError("No ONNX graphs produced")
    # Partitioned networks may share a multi-gigabyte weight file. Every graph
    # records its sidecar digest, and a finished build reads that file once.
    checked_weights = {}
    results = {str(p.relative_to(root)): check_graph(p, root, checked_weights, smoke=method == "published-onnx")
               for p in graphs}
    (root / "graph-check.json").write_text(json.dumps({"graphs": results, "software": versions, "reference": reference,
                          "checks": ["onnx_checker", "cpu_session_load"]}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])

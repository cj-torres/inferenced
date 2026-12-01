"""Offline ONNX build worker, executed by a separately provisioned Python environment."""
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys


def check_graph(graph, root, checked_weights):
    import onnx
    import onnxruntime as ort
    from onnx.external_data_helper import _get_all_tensors, uses_external_data

    model = onnx.load(str(graph), load_external_data=False)
    data_paths = set()
    for tensor in _get_all_tensors(model):
        if not uses_external_data(tensor):
            continue
        fields = {item.key: item.value for item in tensor.external_data}
        relative = Path(fields["location"])
        external = graph.parent / relative
        if relative.is_absolute() or ".." in relative.parts or not external.resolve().is_relative_to(root) or not external.is_file():
            raise ValueError("Graph references missing or nonlocal external data")
        data_paths.add(external)
    del model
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
    return {"sha256": checksum, "external_data": external_files, "inputs": fields(session.get_inputs()), "outputs": fields(session.get_outputs())}


def main(method, task, names):
    root = Path("/output")
    versions = {name: version(name) for name in ("onnx", "onnxruntime")}
    reference = {}
    # The parent binds only the release's selected implementation here. Model
    # files never select or supply the Python code executed by the worker.
    if Path("/recipe.py").is_file():
        import runpy
        reference = runpy.run_path("/recipe.py")["build"](Path("/source"), root)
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
    elif method == "upstream-onnx":
        graphs = [root / name for name in names]
    else:
        raise ValueError("Unknown build method")
    if not graphs:
        raise ValueError("No ONNX graphs produced")
    # Partitioned networks may share a multi-gigabyte weight file. Every graph
    # records its sidecar digest, and a finished build reads that file once.
    checked_weights = {}
    results = {str(p.relative_to(root)): check_graph(p, root, checked_weights) for p in graphs}
    (root / "graph-check.json").write_text(json.dumps({"graphs": results, "software": versions, "reference": reference,
                          "checks": ["onnx_checker", "cpu_session_load"]}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])

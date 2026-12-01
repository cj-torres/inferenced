"""Write a raw broker contract from a checked graph and independent native fixtures."""
import hashlib
import json


def write(path, value):
    path.write_text(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n")


def flat(value):
    if isinstance(value, list):
        for item in value:
            yield from flat(item)
    else:
        yield value


def make_profile(root, row, report):
    method = row["build"]["method"]
    if method == "chronos-forecast":
        graph, reference_file, license_id = "forecast.onnx", "forecast-reference.json", "Apache-2.0"
    elif method == "pulsevad":
        graph, reference_file, license_id = "pulsevad.onnx", "pulse-reference.json", "MIT"
    elif method == "kronos-tokenizer":
        graph, reference_file, license_id = "tokenizer.onnx", "tokenizer-reference.json", "MIT"
    else:
        graph, reference_file, license_id = "speaker.onnx", "speaker-reference.json", "CC-BY-4.0"
    checked = report["graphs"][graph]
    digest = checked["sha256"]
    fixture = json.loads((root / reference_file).read_text())
    dtypes = {"tensor(float)": "float32", "tensor(int64)": "int64"}
    schemas = {side: {v["name"]: {"dtype": dtypes[v["type"]], "shape": v["shape"]}
                      for v in checked[side]} for side in ("inputs", "outputs")}
    cases = []
    for sample in fixture["cases"]:
        if method == "chronos-forecast":
            sample = {"inputs": {"history": [sample["history"]]}, "outputs": {"forecast_quantiles": [sample["forecast_quantiles"]]}}
        case = {side: {key: {**spec, "values": list(flat(sample[side][key]))} for key, spec in schemas[side].items()}
                for side in schemas}
        cases.append(case)
    if len(cases) < 8:
        raise ValueError("At least eight independent native tensor cases are required")
    bundle = root / "bundle"
    bundle.mkdir()
    (root / graph).rename(bundle / graph)
    reference = bundle / "reference.json"
    write(reference, {"version": 1, "baseline": {"engine": fixture["reference"], "revision": row["revision"]}, "cases": cases})
    ref_digest = hashlib.sha256(reference.read_bytes()).hexdigest()
    contract = {"version": 1, "task": "onnx_tensor", "family": row["repository"], "source_revision": row["revision"],
                "baseline_graph_sha256": digest, **schemas,
                "reference": {"version": 1, "path": "reference.json", "sha256": ref_digest, "max_absolute_error": 1e-4,
                              "minimum_cosine": 1, "norm_tolerance": 0.001, "retrieval_top_k": 1, "minimum_top_k_overlap": 1}}
    write(root / "contract.json", contract)
    manifest = {
        "version": 1, "files": [{"path": graph, "size": (bundle / graph).stat().st_size, "sha256": digest},
                                {"path": "reference.json", "size": reference.stat().st_size, "sha256": ref_digest}],
        "provenance": {"source": "https://huggingface.co/" + row["repository"], "revision": row["revision"],
                       "license": license_id, "imported_from": "hf-infget build-onnx"},
        "graph": {"path": graph, "inputs": list(schemas["inputs"]), "outputs": list(schemas["outputs"]),
                  "external_data": [], "allowed_domains": [""]},
    }
    manifest["files"].sort(key=lambda item: item["path"])
    write(root / "manifest.json", manifest)
    report["graphs"]["bundle/" + graph] = report["graphs"].pop(graph)


def make_forward_profile(root, row, report):
    """Seal native fixtures for graphs whose inputs and outputs fit the broker."""
    from math import prod

    native = report["reference"]
    proof = root / "forward-fixtures.json"
    if not proof.is_file():
        return
    checked = report["graphs"]["model.onnx"]
    recipe = json.loads((root / "input-recipe.json").read_text())
    max_tokens = recipe.get("max_tokens")
    dtypes = {"tensor(float)": ("float32", 4), "tensor(int64)": ("int64", 8)}
    schemas = {}
    for side in ("inputs", "outputs"):
        fields = {}
        total = 0
        for arg in checked[side]:
            dimensions = [max_tokens if dim == "tokens" else dim for dim in arg["shape"]]
            if (arg["type"] not in dtypes or not 1 <= len(dimensions) <= 8
                    or any(type(dim) is not int or dim < 1 for dim in dimensions)):
                return
            dtype, width = dtypes[arg["type"]]
            elements = prod(dimensions)
            if elements > 131072:
                return
            total += elements * width
            fields[arg["name"]] = {"dtype": dtype,
                                   "shape": [[1, hi] if dim == "tokens" else hi for dim, hi in zip(arg["shape"], dimensions, strict=True)]}
        if not 1 <= len(fields) <= 16 or total > 1048576:
            return
        schemas[side] = fields
    cases = json.loads(proof.read_text())
    if len(cases) < 8 or checked["external_data"]:
        return
    bundle = root / "bundle"
    bundle.mkdir()
    plan = root / "model.onnx"
    plan.rename(bundle / plan.name)
    reference = bundle / "reference.json"
    write(reference, {"version": 1, "baseline": {**native, "revision": row["revision"]}, "cases": cases})
    ref_digest = hashlib.sha256(reference.read_bytes()).hexdigest()
    contract = {"version": 1, "task": "onnx_tensor", "family": row["repository"], "source_revision": row["revision"],
                "baseline_graph_sha256": checked["sha256"], **schemas,
                "reference": {"version": 1, "path": "reference.json", "sha256": ref_digest,
                              "max_absolute_error": native["tolerance"], "minimum_cosine": 1,
                              "norm_tolerance": 0.001, "retrieval_top_k": 1, "minimum_top_k_overlap": 1}}
    write(root / "contract.json", contract)
    manifest = {
        "version": 1, "files": [{"path": plan.name, "size": (bundle / plan.name).stat().st_size, "sha256": checked["sha256"]},
                                {"path": "reference.json", "size": reference.stat().st_size, "sha256": ref_digest}],
        "provenance": {"source": "https://huggingface.co/" + row["repository"], "revision": row["revision"],
                       "license": row["license"], "imported_from": "hf-infget qualify-onnx"},
        "graph": {"path": plan.name, "inputs": list(schemas["inputs"]), "outputs": list(schemas["outputs"]),
                  "external_data": [], "allowed_domains": [""]},
    }
    write(root / "manifest.json", manifest)
    proof.unlink()
    report["graphs"]["bundle/" + plan.name] = report["graphs"].pop(plan.name)
    report["broker_bundle"] = True

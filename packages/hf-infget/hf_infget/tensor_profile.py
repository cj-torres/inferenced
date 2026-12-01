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

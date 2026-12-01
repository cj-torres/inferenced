from types import SimpleNamespace

import pytest

from system_inference.appliance.graph_contracts import (
    certified_graphs, model_contracts, record_shape_limit, session_contract, validate_graph_blob_sizes, validate_graph_inputs,
    validate_graph_outputs, variant_contracts,
)
from system_inference.protocol import Fault


def arg(name, shape, dtype="tensor(float)"):
    return SimpleNamespace(name=name, shape=shape, type=dtype)


def session(inputs, outputs):
    return SimpleNamespace(get_inputs=lambda: inputs, get_outputs=lambda: outputs)


def wire(shape, dtype="float32"):
    import math

    return {"dtype": dtype, "shape": shape, "values": [1] * math.prod(shape)}


@pytest.mark.parametrize("output", [
    arg("output", ["nnz"]), arg("output", [None]), arg("output", []),
    arg("output", [0]), arg("output", [3, 65536]), arg("output", [32], "tensor(string)"),
])
def test_unrepresentable_or_unbounded_output_disables_tensor_overload(output):
    assert session_contract(session([arg("input", ["batch"])], [output])) is None


def test_unknown_input_dimension_is_independent_and_output_bound_depends_on_inputs():
    graph = session([arg("a", [None, "seq"]), arg("b", [None, "seq"], "tensor(int64)")],
                    [arg("hidden", ["seq", 768])])
    contract = session_contract(graph)
    contract["input_shape_limits"] = [{"a": [2, 3], "b": [1, 3]}]
    symbols = validate_graph_inputs({"a": wire([2, 3]), "b": wire([1, 3], "int64")}, contract)
    assert symbols == {"seq": 3}
    validate_graph_outputs({"hidden": wire([3, 768])}, contract, symbols)
    with pytest.raises(Fault, match="dimensions"):
        validate_graph_inputs({"a": wire([2, 3]), "b": wire([1, 4], "int64")}, contract)
    with pytest.raises(Fault, match="output budget"):
        validate_graph_inputs({"a": wire([1, 171]), "b": wire([1, 171], "int64")}, contract)
    with pytest.raises(Fault, match="Output tensor"):
        validate_graph_outputs({"hidden": wire([2, 768])}, contract, symbols)


def test_only_consistent_sealed_graph_evidence_is_exposed():
    s = session([arg("x", ["batch", 3])], [arg("y", ["batch", 2])])
    model = {"model_id": "m", "artifact_id": "a", "networks": {"encoder": "onnx/enc.onnx"},
             "artifact_manifest": [{"path": "onnx/enc.onnx", "sha256": "f" * 64}]}
    pipeline = SimpleNamespace(sessions={"encoder": SimpleNamespace(session=s)}, qualification_shapes={})
    assert not certified_graphs(model, pipeline)
    pipeline.qualification_shapes["encoder"] = [{"x": [2, 3]}]
    graph_records = certified_graphs(model, pipeline)
    execution = {"model_id": "m", "artifact_id": "a"}
    variant = {"execution": execution, "certified": True, "evidence": {"tensor_graphs": graph_records}}
    old = {"execution": execution, "certified": True, "evidence": {}}
    model["variants"] = [old, variant]
    assert model_contracts(model) == {"encoder": {**session_contract(s), "input_shape_limits": [{"x": [2, 3]}]}}
    assert variant_contracts(model, old) == {}
    assert model_contracts({**model, "networks": {"encoder": "onnx/other.onnx"}}) == {}
    assert model_contracts({**model, "artifact_id": "other"}) == {}
    assert model_contracts({**model, "artifact_manifest": [{"path": "onnx/enc.onnx", "sha256": "e" * 64}]}) == {}
    mismatch = {**graph_records["encoder"], "inputs": {"x": {"shape": ["batch", 4], "dtype": "float32"}},
                "input_shape_limits": [{"x": [2, 4]}]}
    model["variants"].append({**variant, "evidence": {"tensor_graphs": {"encoder": mismatch}}})
    assert model_contracts(model) == {}


def test_qualified_input_shapes_bound_intermediate_work_for_small_outputs():
    limits = []
    for batch, length in [(2, 8), (8, 16), (1, 512), (4, 16)]:
        record_shape_limit(limits, {"ids": [batch, length], "mask": [batch, length]})
    assert len(limits) == 2
    graph = session([arg("ids", ["batch", "seq"]), arg("mask", ["batch", "seq"])],
                    [arg("score", ["batch"])])
    contract = {**session_contract(graph), "input_shape_limits": limits}
    def check(batch, length):
        validate_graph_inputs({name: wire([batch, length]) for name in ("ids", "mask")}, contract)
    check(1, 500)
    check(7, 15)
    for batch, length in [(8, 512), (1, 16384)]:
        with pytest.raises(Fault, match="shapes exercised"):
            check(batch, length)


def test_multiple_devices_advertise_only_jointly_qualified_input_shapes():
    model = {"model_id": "m", "artifact_id": "a", "networks": {"graph": "g.onnx"},
             "artifact_manifest": [{"path": "g.onnx", "sha256": "f" * 64}], "variants": []}
    session_spec = session_contract(session([arg("x", ["batch", "length"])], [arg("score", ["batch"])]))
    for shapes in [([8, 16], [1, 512]), ([4, 20], [1, 400])]:
        graph = {**session_spec, "path": "g.onnx", "sha256": "f" * 64,
                 "input_shape_limits": [{"x": shape} for shape in shapes]}
        model["variants"].append({"execution": {"model_id": "m", "artifact_id": "a"}, "certified": True,
                                  "evidence": {"tensor_graphs": {"graph": graph}}})
    assert model_contracts(model)["graph"]["input_shape_limits"] == [{"x": [4, 16]}, {"x": [1, 400]}]


def test_binary_tensors_share_a_bounded_budget_and_use_exact_registered_ids():
    token = 'b_' + 'L' * 22
    limit = 2**21
    graph = session([arg("a", ["n"]), arg("b", ["n"])], [arg("sum", [1])])
    spec = {**session_contract(graph), "input_shape_limits": [{"a": [limit+1], "b": [limit+1]}]}
    def blobs(n):
        return {name: {"dtype": "float32", "shape": [n], "blob_id": token} for name in ("a", "b")}
    inputs = blobs(limit)
    assert validate_graph_inputs(inputs, spec) == {"n": limit}
    validate_graph_blob_sizes(inputs, {token: limit*4})
    with pytest.raises(Fault, match="size differs"):
        validate_graph_blob_sizes(inputs, {token: limit*4-1})
    with pytest.raises(Fault, match="aggregate byte"):
        validate_graph_inputs(blobs(limit+1), spec)
    with pytest.raises(Fault, match="exactly one"):
        validate_graph_inputs({**inputs, "a": {**inputs["a"], "values": [3]}}, spec)
    for bad in ['b_a', '../private', 'b_' + 'a'*21 + '/', None, 4]:
        with pytest.raises(Fault, match="blob ID"):
            validate_graph_inputs({**inputs, "a": {**inputs["a"], "blob_id": bad}}, spec)

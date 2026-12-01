"""Named ONNX network signatures measured during package qualification.

Inputs use bounded JSON or an uploaded little-endian array. Output
dimensions must be fixed or bound by input dimensions so callers cannot select
an output that is already known to exceed the budget before starting the run.
"""
import math
import re

from ..protocol import Fault
from ..tensors import DTYPES, MAX_ELEMENTS, NAME, validate_tensors


WIRE_BYTES = 1024**2
BINARY_INPUT_BYTES = 16 * 1024**2
BLOB_ID = re.compile(r'b_[A-Za-z0-9_-]{22,64}\Z')
ORT_DTYPES = {"tensor(float)": "float32", "tensor(int64)": "int64"}
MAX_SHAPE_LIMITS = 16


def _covers(limit, shapes):
    return all(all(n <= maximum for n, maximum in zip(shape, limit[name], strict=True))
               for name, shape in shapes.items())


def record_shape_limit(limits, shapes):
    """Keep bounded, joint input shapes actually exercised by the reference checks."""
    if any(0 in shape for shape in shapes.values()) or any(_covers(limit, shapes) for limit in limits):
        return
    # [batch=8, length=16] and [batch=1, length=512] are distinct resource
    # envelopes. They never grant the untested combination [8, 512].
    limits[:] = [prev for prev in limits if not _covers(shapes, prev)]
    if len(limits) < MAX_SHAPE_LIMITS:
        limits.append(shapes)


def _valid_limits(limits, inputs):
    if not isinstance(limits, list) or not 1 <= len(limits) <= MAX_SHAPE_LIMITS:
        return False
    for limit in limits:
        if not isinstance(limit, dict) or limit.keys() != inputs.keys():
            return False
        symbols = {}
        for name, shape in limit.items():
            declared = inputs[name]['shape']
            if not isinstance(shape, list) or len(shape) != len(declared):
                return False
            for dim, actual in zip(declared, shape):
                if type(actual) is not int or not 1 <= actual < 2**31:
                    return False
                if isinstance(dim, str):
                    dim = symbols.setdefault(dim, actual)
                if dim is not None and dim != actual:
                    return False
    return True


def _fits_wire(contract):
    """Check the smallest permitted call as well as the declared tensor types."""
    input_symbols = set()
    for side in ("inputs", "outputs"):
        specs = contract[side]
        if not isinstance(specs, dict) or not 1 <= len(specs) <= 16:
            return False
        elements = byte_count = 0
        for name, spec in specs.items():
            if not isinstance(name, str) or not NAME.fullmatch(name):
                return False
            if not isinstance(spec, dict) or set(spec) != {"dtype", "shape"}:
                return False
            dtype, shape = spec["dtype"], spec["shape"]
            if not isinstance(dtype, str) or dtype not in DTYPES or not isinstance(shape, list) or not 1 <= len(shape) <= 8:
                return False
            minimum = 1
            for dim in shape:
                if type(dim) is int and 1 <= dim <= BINARY_INPUT_BYTES // DTYPES[dtype]:
                    minimum *= dim
                elif isinstance(dim, str) and 0 < len(dim) <= 128:
                    if side == "inputs":
                        input_symbols.add(dim)
                    elif dim not in input_symbols:
                        return False
                elif dim is not None or side == "outputs":
                    return False
            elements += minimum
            byte_count += minimum * DTYPES[dtype]
        if side == "outputs" and (byte_count > WIRE_BYTES or elements > MAX_ELEMENTS):
            return False
        if side == "inputs" and byte_count > BINARY_INPUT_BYTES:
            return False
    return True


def session_contract(session):
    """Read ORT NodeArgs in the worker, without importing ORT in the daemon."""
    contract = {}
    for side, args in (("inputs", session.get_inputs()), ("outputs", session.get_outputs())):
        contract[side] = {node.name: {"dtype": ORT_DTYPES.get(node.type), "shape": node.shape} for node in args}
        if len(contract[side]) != len(args):
            return None
    return contract if _fits_wire(contract) else None


def certified_graphs(model, pipeline):
    """Record each eligible graph's signature and sealed asset identity."""
    files = {record["path"]: record["sha256"] for record in model["artifact_manifest"]}
    records = {}
    for role, path in model["networks"].items():
        contract = session_contract(pipeline.sessions[role].session)
        limits = pipeline.qualification_shapes.get(role, [])
        if contract is not None and _valid_limits(limits, contract["inputs"]):
            records[role] = {"path": path, "sha256": files[path], **contract, "input_shape_limits": limits}
    return records


def variant_contracts(model, variant):
    """Read local evidence only for its original artifact and logical graph."""
    execution = variant.get("execution", {})
    if (variant.get("certified") is not True or execution.get("model_id") != model["model_id"]
            or execution.get("artifact_id") != model.get("artifact_id")):
        return {}
    files = {record["path"]: record["sha256"] for record in model.get("artifact_manifest", ())}
    result = {}
    for role, record in variant.get("evidence", {}).get("tensor_graphs", {}).items():
        path = model.get("networks", {}).get(role)
        if path not in files or record.get("path") != path or record.get("sha256") != files[path]:
            continue
        contract = {"inputs": record.get("inputs"), "outputs": record.get("outputs")}
        limits = record.get("input_shape_limits")
        if _fits_wire(contract) and _valid_limits(limits, contract["inputs"]):
            result[role] = {**contract, "input_shape_limits": limits}
    return result


def model_contracts(model):
    """Discover compatible overloads without checking out or loading weights."""
    result = {}
    conflicts = set()
    for variant in model.get("variants", ()):
        for role, contract in variant_contracts(model, variant).items():
            if role not in result:
                result[role] = contract
                continue
            if any(result[role][side] != contract[side] for side in ("inputs", "outputs")):
                conflicts.add(role)
                continue
            # A device may have exercised shorter sequences than another. The
            # public contract must fit whichever eligible execution is selected.
            joint = []
            for left in result[role]["input_shape_limits"]:
                for right in contract["input_shape_limits"]:
                    shape = {name: list(map(min, left[name], right[name])) for name in left}
                    record_shape_limit(joint, shape)
            result[role] = {**contract, "input_shape_limits": joint}
    return {role: contract for role, contract in result.items() if role not in conflicts}


def validate_graph_inputs(tensors, contract):
    """Validate concrete named inputs and preflight all resulting output sizes."""
    if not isinstance(tensors, dict):
        raise Fault("PROTOCOL_ERROR", "Expected named input tensors")
    if tensors.keys() != contract["inputs"].keys():
        raise Fault("PROFILE_MISMATCH", "Tensor input names differ from the selected network")
    symbols = {}
    inline = {}
    total_input_bytes = 0
    for name, spec in contract["inputs"].items():
        tensor = tensors[name]
        if not isinstance(tensor, dict) or set(tensor) not in (
                {"dtype", "shape", "values"}, {"dtype", "shape", "blob_id"}):
            raise Fault("PROTOCOL_ERROR", "Supply exactly one values array or uploaded blob per input")
        if "blob_id" in tensor:
            if not isinstance(tensor["blob_id"], str) or not BLOB_ID.fullmatch(tensor["blob_id"]):
                raise Fault("PROTOCOL_ERROR", "Invalid tensor blob ID")
        else:
            inline[name] = tensor
        shape = tensor["shape"]
        if not isinstance(shape, list) or any(type(n) is not int or not 1 <= n <= BINARY_INPUT_BYTES for n in shape):
            raise Fault("PROTOCOL_ERROR", "Invalid tensor shape")
        if tensor["dtype"] != spec["dtype"] or len(shape) != len(spec["shape"]):
            raise Fault("PROFILE_MISMATCH", "Tensor dtype or rank differs from the selected network")
        total_input_bytes += math.prod(shape) * DTYPES[spec["dtype"]]
        if total_input_bytes > BINARY_INPUT_BYTES:
            raise Fault("INPUT_TOO_LARGE", "Input tensors exceed the aggregate byte budget")
        for expected, actual in zip(spec["shape"], shape, strict=True):
            if isinstance(expected, str):
                expected = symbols.setdefault(expected, actual)
            if expected is not None and expected != actual:
                raise Fault("PROFILE_MISMATCH", "Tensor dimensions disagree with the selected network")
    if inline:
        try:
            validate_tensors(inline, maximum_bytes=WIRE_BYTES)
        except OverflowError:
            raise Fault("PROTOCOL_ERROR", "Floating-point tensor value exceeds the supported range") from None
    total_elements = total_bytes = 0
    for spec in contract["outputs"].values():
        count = math.prod(symbols.get(dim, dim) for dim in spec["shape"])
        total_elements += count
        total_bytes += count * DTYPES[spec["dtype"]]
    if total_elements > MAX_ELEMENTS or total_bytes > WIRE_BYTES:
        raise Fault("INPUT_TOO_LARGE", "Selected input shapes would exceed the network output budget")
    shapes = {name: tensor["shape"] for name, tensor in tensors.items()}
    if not any(_covers(limit, shapes) for limit in contract["input_shape_limits"]):
        raise Fault("INPUT_TOO_LARGE", "Tensor dimensions exceed the shapes exercised during qualification")
    return symbols


def validate_graph_blob_sizes(tensors, sizes):
    """Bind each validated tensor shape/dtype to the exact staged byte length."""
    for tensor in tensors.values():
        if "blob_id" in tensor:
            expected = math.prod(tensor["shape"]) * DTYPES[tensor["dtype"]]
            if sizes.get(tensor["blob_id"]) != expected:
                raise Fault("INPUT_LIMIT", "Tensor blob size differs from its declared shape and dtype")


def validate_graph_outputs(tensors, contract, symbols):
    """Check the actual reply against its input-bound shape and transport."""
    validate_tensors(tensors, maximum_bytes=WIRE_BYTES)
    if tensors.keys() != contract["outputs"].keys():
        raise Fault("PROFILE_MISMATCH", "Tensor output names differ from the selected network")
    for name, spec in contract["outputs"].items():
        expected = [symbols.get(dim, dim) for dim in spec["shape"]]
        if tensors[name]["dtype"] != spec["dtype"] or tensors[name]["shape"] != expected:
            raise Fault("PROFILE_MISMATCH", "Output tensor differs from the selected network signature")

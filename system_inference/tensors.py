"""Bounded dense tensor transport shared by clients, broker and task adapter.

Wire values are flat row-major JSON numbers, independent of machine byte order.
Only float32 and exactly representable int64 values are supported in protocol 1.
No native allocation is required to validate an untrusted tensor envelope.
"""
import math
import re
from .protocol import Fault

NAME = re.compile(r'[A-Za-z_][A-Za-z0-9_.:/-]{0,127}\Z')
DTYPES = {'float32': 4, 'int64': 8}
MAX_ELEMENTS = 131072


def validate_schema(schema):
    if not isinstance(schema, dict) or not 1 <= len(schema) <= 16:
        raise Fault('BACKEND_INCOMPATIBLE', 'Invalid tensor schema')
    for name, spec in schema.items():
        if not NAME.fullmatch(name) or not isinstance(spec, dict) or set(spec) != {'dtype', 'shape'} or spec['dtype'] not in DTYPES:
            raise Fault('BACKEND_INCOMPATIBLE', 'Invalid tensor specification')
        shape = spec['shape']
        if not isinstance(shape, list) or not 1 <= len(shape) <= 8:
            raise Fault('BACKEND_INCOMPATIBLE', 'Tensor rank out of bounds')
        maximum = 1
        for dim in shape:
            bounds = [dim, dim] if type(dim) is int else dim
            if not isinstance(bounds, list) or len(bounds) != 2 or any(type(v) is not int for v in bounds) or not 1 <= bounds[0] <= bounds[1] <= MAX_ELEMENTS:
                raise Fault('BACKEND_INCOMPATIBLE', 'Invalid tensor dimension bounds')
            maximum *= bounds[1]
        if maximum > MAX_ELEMENTS:
            raise Fault('BACKEND_INCOMPATIBLE', 'Tensor schema exceeds allocation bound')


def validate_tensors(tensors, schema=None, *, maximum_bytes=1048576):
    if not isinstance(tensors, dict) or not 1 <= len(tensors) <= 16:
        raise Fault('PROTOCOL_ERROR', 'Expected bounded named tensors')
    if schema is not None and set(tensors) != set(schema):
        raise Fault('PROFILE_MISMATCH', 'Tensor names differ from model contract')
    total = 0
    for name, tensor in tensors.items():
        if not isinstance(name, str) or not NAME.fullmatch(name) or not isinstance(tensor, dict) or set(tensor) != {'dtype', 'shape', 'values'}:
            raise Fault('PROTOCOL_ERROR', 'Invalid tensor envelope')
        dtype, shape, values = tensor['dtype'], tensor['shape'], tensor['values']
        if not isinstance(dtype, str) or dtype not in DTYPES or not isinstance(shape, list) or not 1 <= len(shape) <= 8 or any(type(v) is not int or not 1 <= v <= MAX_ELEMENTS for v in shape):
            raise Fault('PROTOCOL_ERROR', 'Invalid tensor dtype or shape')
        count = math.prod(shape)
        total += count * DTYPES[dtype]
        if count > MAX_ELEMENTS or total > maximum_bytes:
            raise Fault('INPUT_TOO_LARGE', 'Tensor allocation bound exceeded')
        if not isinstance(values, list) or len(values) != count:
            raise Fault('PROTOCOL_ERROR', 'Tensor cardinality differs from shape')
        if dtype == 'float32':
            if any(type(x) not in (float, int) or not math.isfinite(x) or abs(x) > 3.4028234663852886e38 for x in values):
                raise Fault('PROTOCOL_ERROR', 'Invalid float32 tensor value')
        elif any(type(x) is not int or abs(x) > 2**53-1 for x in values):
            raise Fault('PROTOCOL_ERROR', 'Integer exceeds exact JSON tensor range')
        if schema is not None:
            spec = schema[name]
            if dtype != spec['dtype'] or len(shape) != len(spec['shape']):
                raise Fault('PROFILE_MISMATCH', 'Tensor dtype or rank differs from profile')
            for size, dim in zip(shape, spec['shape']):
                lo, hi = (dim, dim) if type(dim) is int else dim
                if not lo <= size <= hi:
                    raise Fault('INPUT_TOO_LARGE', 'Tensor shape is outside certified bounds')
    return total


def from_array(array):
    return {'dtype': str(array.dtype), 'shape': list(array.shape), 'values': array.reshape(-1).tolist()}


def validate_contract(contract):
    from .registry import keys, HEX, safe_relative, fail
    keys(contract, {'version','task','family','source_revision','baseline_graph_sha256','inputs','outputs','reference'})
    if contract['version'] != 1 or contract['task'] != 'onnx_tensor' or not HEX.fullmatch(str(contract['baseline_graph_sha256'])):
        fail('Invalid tensor model identity')
    for field in ('family','source_revision'):
        if not isinstance(contract[field], str) or not 1 <= len(contract[field]) <= 256: fail('Invalid model lineage')
    validate_schema(contract['inputs']); validate_schema(contract['outputs'])
    ref = contract['reference']
    keys(ref, {'version','path','sha256','max_absolute_error','minimum_cosine','norm_tolerance','retrieval_top_k','minimum_top_k_overlap'})
    safe_relative(ref['path'])
    if ref['version'] != 1 or not HEX.fullmatch(str(ref['sha256'])): fail('Invalid reference digest')
    if type(ref['max_absolute_error']) not in (int,float) or not math.isfinite(ref['max_absolute_error']) or not 0 <= ref['max_absolute_error'] <= .01: fail('Invalid tensor tolerance')
    # Legacy evidence envelope fields are neutral for generic tensors; they
    # cannot be mistaken for a cosine-normalized embedding certificate.
    if (ref['minimum_cosine'],ref['norm_tolerance'],ref['retrieval_top_k'],ref['minimum_top_k_overlap']) != (1, .001, 1, 1): fail('Invalid generic reference envelope')

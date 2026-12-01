"""Bounded strict wire protocol shared by the supervisor and test clients."""
import asyncio
import json
import math
import re
import struct

MAX_REQUEST = 262144
MAX_RESPONSE = 4194304
ID = re.compile(r'^[A-Za-z0-9_.:-]{1,96}$')
PROFILE = re.compile(r'^sha256:[0-9a-f]{64}$')

class Fault(Exception):
    def __init__(self, code, message='', retryable=False):
        self.code, self.message, self.retryable = code, message or code, retryable
        super().__init__(self.message)
    def public(self):
        return {'code': self.code, 'message': self.message[:256], 'retryable': self.retryable}

def strict_loads(raw):
    def pairs(items):
        d = {}
        for k, v in items:
            if k in d: raise ValueError('duplicate key')
            d[k] = v
        return d
    def invalid(_): raise ValueError('nonfinite number')
    def finite(raw):
        value=float(raw)
        if not math.isfinite(value):raise ValueError('nonfinite number')
        return value
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid, parse_float=finite)

def encode(value, maximum=MAX_RESPONSE):
    raw = json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(',', ':')).encode('utf-8')
    if len(raw) > maximum: raise Fault('RESOURCE_EXHAUSTED', 'Serialized response exceeds the wire limit')
    return struct.pack('!I', len(raw)) + raw

async def receive(reader, maximum=MAX_REQUEST):
    # An idle connection can wait; a partially sent frame cannot hold resources.
    first = await reader.readexactly(1)
    async with asyncio.timeout(5):
        header = first + await reader.readexactly(3)
        size = struct.unpack('!I', header)[0]
        if size == 0 or size > maximum: raise Fault('PROTOCOL_ERROR', 'Frame size out of bounds')
        raw = await reader.readexactly(size)
    try: return strict_loads(raw.decode('utf-8', 'strict'))
    except (ValueError, UnicodeError, RecursionError): raise Fault('PROTOCOL_ERROR', 'Invalid strict JSON') from None

def exact(obj, keys, required=None):
    if not isinstance(obj, dict) or set(obj)-set(keys) or set(required or [])-set(obj):
        raise Fault('PROTOCOL_ERROR', 'Invalid object fields')

def integer(x, lo, hi):
    return type(x) is int and lo <= x <= hi

def validate_request(req):
    exact(req, ('version','request_id','method','timeout_ms','params'), ('version','request_id','method','timeout_ms','params'))
    if type(req['version']) is not int or req['version'] != 1: raise Fault('PROTOCOL_ERROR', 'Unsupported protocol version')
    if not isinstance(req['request_id'], str) or not ID.fullmatch(req['request_id']): raise Fault('PROTOCOL_ERROR', 'Invalid request ID')
    method, p = req['method'], req['params']
    schemas = {
        'hello': (('versions',),()), 'list_profiles': (('offset','limit'),()),
        'resolve_profile': (('name',),('name',)),
        'run': (('lease','profile_id','tensors'),('lease','profile_id','tensors')),
        'describe_profile': (('profile_id',),('profile_id',)),
        'acquire': (('profile_id','service_class','placement','device_kind','cpu_graph_fallback','workload'),('profile_id',)),
        'embed': (('lease','profile_id','purpose','texts'),('lease','profile_id','purpose','texts')),
        'renew': (('lease',),('lease',)), 'release': (('lease',),('lease',)),
        'cancel': (('request_id',),('request_id',)), 'get_status': (('lease','request_id'),())}
    if not isinstance(method,str) or method not in schemas: raise Fault('PROTOCOL_ERROR','Unknown method')
    if not integer(req['timeout_ms'],1,60000): raise Fault('PROTOCOL_ERROR','Invalid timeout')
    exact(p, *schemas[method])
    if 'profile_id' in p and (not isinstance(p['profile_id'],str) or not PROFILE.fullmatch(p['profile_id'])):
        raise Fault('PROTOCOL_ERROR','Invalid profile ID')
    if 'lease' in p and (not isinstance(p['lease'],str) or not ID.fullmatch(p['lease'])): raise Fault('PROTOCOL_ERROR','Invalid lease')
    if 'request_id' in p and (not isinstance(p['request_id'],str) or not ID.fullmatch(p['request_id'])): raise Fault('PROTOCOL_ERROR','Invalid request ID')
    if 'offset' in p and not integer(p['offset'],0,10000): raise Fault('PROTOCOL_ERROR','Invalid offset')
    if 'limit' in p and not integer(p['limit'],1,100): raise Fault('PROTOCOL_ERROR','Invalid limit')
    if 'versions' in p and (not isinstance(p['versions'],list) or not p['versions'] or len(p['versions'])>8 or any(type(v) is not int for v in p['versions']) or 1 not in p['versions']):
        raise Fault('PROTOCOL_ERROR','No compatible version')
    if method == 'resolve_profile':
        if not isinstance(p['name'],str) or not 1<=len(p['name'])<=128:raise Fault('PROTOCOL_ERROR','Invalid model name')
    if method == 'run':
        from .tensors import validate_tensors
        validate_tensors(p['tensors'])
    if method == 'acquire':
        if p.get('service_class','interactive') not in ('interactive','background'): raise Fault('PROTOCOL_ERROR','Invalid service class')
        if p.get('placement','auto') not in ('auto','cpu','gpu','npu','accelerator_preferred','accelerator_required'): raise Fault('PROTOCOL_ERROR','Invalid placement')
        if 'device_kind' in p and p['device_kind'] not in ('cpu','gpu','npu'):raise Fault('PROTOCOL_ERROR','Invalid device class')
        if 'cpu_graph_fallback' in p and p['cpu_graph_fallback'] not in ('allow','deny'):raise Fault('PROTOCOL_ERROR','Invalid graph fallback rule')
        from .hardware import placement_constraints
        placement_constraints(p.get('placement','auto'),p.get('device_kind'),p.get('cpu_graph_fallback'))
        if 'workload' in p:
            exact(p['workload'],('batch_size','tokens','expected_runs'))
            for k,v in p['workload'].items():
                if not integer(v,1,8192 if k=='tokens' else 32 if k=='batch_size' else 1024):raise Fault('PROTOCOL_ERROR','Invalid workload hint')
    if method == 'embed':
        if p['purpose'] not in ('query','document'): raise Fault('PROTOCOL_ERROR','Invalid purpose')
        xs=p['texts']; limit=8 if p['purpose']=='query' else 32
        if not isinstance(xs,list) or not 1<=len(xs)<=limit: raise Fault('INPUT_TOO_LARGE','Batch size out of bounds')
        if any(not isinstance(x,str) or not x.strip() for x in xs): raise Fault('PROTOCOL_ERROR','Every input must be nonblank text')
        try: lengths=[len(x.encode('utf-8','strict')) for x in xs]
        except UnicodeError: raise Fault('PROTOCOL_ERROR','Invalid UTF-8 text') from None
        if max(lengths)>65536 or sum(lengths)>MAX_REQUEST: raise Fault('INPUT_TOO_LARGE','Text byte limit exceeded')
    return req

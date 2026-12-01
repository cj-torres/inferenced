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

"""Strict bounded metadata and filesystem primitives for the package store."""
import hashlib,json,os,re,stat,unicodedata
from pathlib import Path
from functools import lru_cache
from jsonschema import Draft202012Validator
from ...protocol import Fault,strict_loads,exact,integer
from ...registry import canonical,hash_file,digest
from ..catalogue import atomic_json

@lru_cache(maxsize=16)
def validator(name):
    return Draft202012Validator(strict_loads((Path(__file__).parent/'data'/(name+'.schema.json')).read_text()))

def validate(value,name):
    if any(validator(name).iter_errors(value)):raise Fault('PROTOCOL_ERROR','Invalid '+name+' document')
    canonical(value)
    return value

def read(path,limit=16*1024**2):
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
    with os.fdopen(fd,'rb') as f:
        st=os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_size>limit:raise Fault('INPUT_LIMIT','Invalid metadata file')
        return strict_loads(f.read(limit+1).decode('utf-8'))

def relative(value):
    if not isinstance(value,str) or not 1<=len(value.encode())<=1024 or value.startswith('/') or '\\' in value or any(ord(c)<32 or ord(c)==127 for c in value) or any(p in ('','.','..') for p in value.split('/')) or unicodedata.normalize('NFC',value)!=value:
        raise Fault('PROTOCOL_ERROR','Unsafe relative asset path')
    return value

def owned_token(value,prefix):
    if not isinstance(value,str) or not re.fullmatch(prefix+r'_[A-Za-z0-9_-]{22,96}',value):raise Fault('STALE_HANDLE','Unknown owned object')
    return value

def fsync_dir(path):
    fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:os.fsync(fd)
    finally:os.close(fd)

def operation(key):
    if not isinstance(key,str) or not re.fullmatch(r'[A-Za-z0-9._:-]{16,96}',key):raise Fault('PROTOCOL_ERROR','Invalid idempotency key')
    return key

def identity(domain,value):return 'sha256:'+hashlib.sha256(domain.encode()+b'\0'+canonical(value)).hexdigest()

import asyncio
import json
import struct
import pytest
from system_inference.protocol import Fault,encode,strict_loads,validate_request,receive
from system_inference.config import load_config

def request(method='hello',params=None):
    return {'version':1,'request_id':'x','method':method,'params':params or {},'timeout_ms':1000}

@pytest.mark.parametrize('raw',['{"x":1,"x":2}','{"x":NaN}','{"x":Infinity}','{"x":-Infinity}'])
def test_strict_json(raw):
    with pytest.raises(ValueError):strict_loads(raw)

@pytest.mark.parametrize('change',[{'version':True},{'timeout_ms':True},{'timeout_ms':0},{'timeout_ms':60001},{'method':'execute'},{'extra':'ignored'},{'request_id':'bad id'},{'params':{'unused':1}}])
def test_invalid_envelope(change):
    with pytest.raises(Fault):validate_request(request()|change)

def test_oversized_frame_rejected_before_payload():
    async def check():
        r=asyncio.StreamReader();r.feed_data(struct.pack('!I',262145))
        with pytest.raises(Fault):await receive(r)
    asyncio.run(check())

def test_serialized_response_cap():
    with pytest.raises(Fault):encode({'value':'"'*50},40)

@pytest.mark.parametrize('texts',[[],[' '],['x'*65537],['x']*9,['\ud800']])
def test_text_input_bounds(texts):
    with pytest.raises(Fault):validate_request(request('embed',{'lease':'l','profile_id':'sha256:'+'a'*64,'purpose':'query','texts':texts}))

def test_acquire_denies_option_injection():
    with pytest.raises(Fault):validate_request(request('acquire',{'profile_id':'sha256:'+'a'*64,'provider_options':{'library':'/tmp/a.so'}}))

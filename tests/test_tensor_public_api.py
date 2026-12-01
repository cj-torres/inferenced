import pytest
from types import SimpleNamespace
from system_inference.appliance.service import PackageAPI
from system_inference.protocol import Fault

MODEL={'model_id':'sha256:'+'a'*64,'legacy_profile_id':'sha256:'+'a'*64,'task':'tensor','contract':{'inputs':{'x':{'dtype':'float32','shape':[[1,8],4]}}}}

def api():
    value=PackageAPI.__new__(PackageAPI);value.model=lambda uid,ref:MODEL
    value.catalogue=SimpleNamespace(document={})
    value.broker=SimpleNamespace(config={'identities':{'1000':{'classes':['interactive'],'purposes':['run']}}})
    value.jobs=SimpleNamespace(create=lambda *a,**k:pytest.fail('Invalid input must fail before creating a job'))
    return value

@pytest.mark.parametrize('change',[{'timeout_ms':0},{'timeout_ms':True},{'schedule':{'command':'sh'}},{'schedule':{'service_class':'background'}},{'extra':'field'}])
def test_invalid_tensor_requests_fail_before_loading(change):
    request={'model':'tensor','input':{'x':{'dtype':'float32','shape':[1,4],'values':[1,2,3,4]}},**change}
    with pytest.raises(Fault):api().submit_tensor(1000,request)

def test_tensor_purpose_denied():
    value=api();value.broker.config['identities']['1000']['purposes']=['query']
    with pytest.raises(Fault,match='not permitted'):value.submit_tensor(1000,{'model':'tensor','input':{'x':{'dtype':'float32','shape':[1,4],'values':[1,2,3,4]}}})

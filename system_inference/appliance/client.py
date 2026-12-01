"""Compatibility import of the separately installed dependency-free client."""
from inference_client.client import *
from inference_client.client import API as SharedAPI
from inference_client.protocol import Fault as SharedFault
from ..protocol import Fault
from functools import wraps

def legacy_errors(method):
    @wraps(method)
    def call(*args,**kwargs):
        try:return method(*args,**kwargs)
        except SharedFault as error:
            converted=Fault(error.code,error.message,error.retryable)
            if hasattr(error,'stage'):converted.stage=error.stage
            raise converted from None
    return call

class API(SharedAPI):
    call=legacy_errors(SharedAPI.call)
    wait=legacy_errors(SharedAPI.wait)
    upload=legacy_errors(SharedAPI.upload)

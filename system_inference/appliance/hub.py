"""Retired acquisition API: inferenced accepts local bytes only."""
from .source_receipt import CONFIG_FILES, verify_receipt
from ..protocol import Fault

def resolve(*args, **kwargs):
    raise Fault('UNSUPPORTED_CAPABILITY', 'Source resolution moved to the separately installed hf-infget client')

def acquire(*args, **kwargs):
    raise Fault('UNSUPPORTED_CAPABILITY', 'Network acquisition is not part of inferenced; use hf-infget import')

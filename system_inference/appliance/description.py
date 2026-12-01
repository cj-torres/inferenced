"""Public model descriptions expose contracts without private storage paths."""

def describe(model,defaults,*,resolved=False):
    result={key:model[key] for key in ('model_id','package_id','state','task','source','recipe','vector_space_id','artifact_id','contract','legacy_profile_id') if key in model}
    result['registration_state']='REGISTERED'
    result['runtime_state']='CHECKED_AT_LOAD'
    from .io_contracts import describe_io
    result['io']=describe_io(model)
    result['input_overloads'] = input_overloads(model, result['io'])
    result['defaults']=defaults
    result['executions']=[{'execution_id':v['execution']['execution_id'],'device':v['execution']['device'],'precision':v['execution']['precision'],
        'provider':v['execution']['provider'],'cpu_graph_fallback':v['execution']['cpu_graph_fallback'],'certified':v['certified'],
        'performance':v['performance'],'memory_bytes':v['memory_bytes'],'device_memory_bytes':v['device_memory_bytes']} for v in model.get('variants',[])]
    if resolved:
        result['resolved']={'settings':{key:{'value':value,'origin':'recipe'} for key,value in model.get('contract',{}).get('settings',{}).items()},
            'defaults':{key:{'value':value,'origin':'named_override','semantic':False} for key,value in defaults.items()},
            'processor_assets':model.get('contract',{}).get('processor_assets',[]),'network_roles':model.get('networks',{}),
            'supported_scheduling_overrides':['device','cpu_graph_fallback','service_class','expected_runs']}
    return result


def input_overloads(model, io):
    """List public input forms for this registration without loading its networks."""
    from .graph_contracts import BINARY_INPUT_BYTES, WIRE_BYTES, model_contracts
    from ..tensors import MAX_ELEMENTS
    if model['task'] == 'tensor':
        return [{'input_type': 'tensor', 'task': 'tensor', 'method': 'infer.submit',
                 'input_encodings': ['values'], 'inputs': model['contract']['inputs'],
                 'outputs': model['contract']['outputs']}]
    overloads = [{'input_type': 'natural', 'task': model['task'], 'method': 'infer.submit',
                  'modalities': io['input_modalities'], 'recipe': model.get('recipe')}]
    for network, contract in sorted(model_contracts(model).items()):
        overloads.append({'input_type': 'tensor', 'task': 'tensor', 'method': 'infer.submit',
                          'network': network, 'requires_network': len(model['networks']) > 1,
                          'inputs': contract['inputs'], 'outputs': contract['outputs'],
                          'input_shape_limits': contract['input_shape_limits'],
                          'input_encodings': ['values', 'blob_id'], 'blob_byte_order': 'little',
                          'max_input_bytes': BINARY_INPUT_BYTES, 'max_inline_bytes': WIRE_BYTES,
                          'max_output_bytes': WIRE_BYTES, 'max_output_elements': MAX_ELEMENTS})
    return overloads

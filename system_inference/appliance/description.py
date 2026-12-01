"""Public model descriptions expose contracts without private storage paths."""

def describe(model,defaults,*,resolved=False):
    result={key:model[key] for key in ('model_id','package_id','state','task','source','recipe','vector_space_id','artifact_id','contract','legacy_profile_id') if key in model}
    result['registration_state']='REGISTERED'
    result['runtime_state']='CHECKED_AT_LOAD'
    from .io_contracts import describe_io
    result['io']=describe_io(model)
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

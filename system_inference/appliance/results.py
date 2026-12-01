"""Task result validation shared by the supervisor and Python transport client."""
from ..protocol import Fault

def validate_worker_result(value, model, execution_id, request):
    validate(value, model_id=model['model_id'], execution_id=execution_id, task=request['task'])
    if request['task'] == 'tensor':
        from .graph_contracts import model_contracts, validate_graph_inputs, validate_graph_outputs
        network = request['network']
        if value.get('network') != network:
            raise Fault('PROFILE_MISMATCH', 'Worker returned tensors from a different graph')
        contract = model_contracts(model)[network]
        symbols = validate_graph_inputs(request['input'], contract)
        validate_graph_outputs(value['outputs'], contract, symbols)
    if request['task'] == 'scoring' and len(value['scores']) != len(request['input']['candidates']):
        raise Fault('PROFILE_MISMATCH', 'Score count differs from the number of requested candidates')
    if request['task'] == 'embedding':
        contract = model['contract']
        dimension = contract.get('settings', {}).get('dimension', contract.get('dimension'))
        if (value['receipt']['vector_space_id'] != model['vector_space_id']
                or len(value['vectors']) != len(request['input']['items'])
                or (dimension is not None and dimension != value['dimension'])):
            raise Fault('PROFILE_MISMATCH', 'Embedding result differs from the requested batch or registered vector space')
    return value


def validate(value, **expected):
    from inference_client.results import validate as validate_public_result
    from inference_client.protocol import Fault as ClientFault
    try:
        return validate_public_result(value, **expected)
    except ClientFault as error:
        raise Fault(error.code, error.message, error.retryable) from None

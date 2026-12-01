"""Task result validation shared by the supervisor and Python transport client."""
import math,re
from .protocol import Fault

IDENTITY=re.compile(r'^sha256:[0-9a-f]{64}$')


def validate(value,*,model_id=None,execution_id=None,task=None):
    def require(condition):
        if not condition:raise Fault('PROTOCOL_ERROR','Invalid natural-input result')
    def finite(number):return type(number) in (int,float) and math.isfinite(number)
    def integer(number,low,high):return type(number) is int and low<=number<=high
    require(isinstance(value,dict) and value.get('task') in ('embedding','scoring','transcription','generation','tensor'))
    require(task is None or value['task']==task)
    receipt=value.get('receipt');require(isinstance(receipt,dict))
    for name,wanted in [('model_id',model_id),('execution_id',execution_id)]:
        observed=receipt.get(name);require(isinstance(observed,str) and IDENTITY.fullmatch(observed) and (wanted is None or observed==wanted))
    require(receipt.get('placement') in ('cpu','gpu','npu'))
    if 'catalogue_generation' in receipt:require(integer(receipt['catalogue_generation'],1,2**53-1))
    if value['task']=='tensor':
        outputs = value.get('outputs')
        require(isinstance(outputs, dict) and 1 <= len(outputs) <= 16)
        require('network' not in value or isinstance(value['network'], str))
        total_bytes = 0
        for name, tensor in outputs.items():
            require(isinstance(name, str) and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_.:/-]{0,127}', name))
            require(isinstance(tensor, dict) and tensor.keys() == {'dtype', 'shape', 'values'})
            dtype, shape, values = tensor['dtype'], tensor['shape'], tensor['values']
            require(dtype in ('float32', 'int64') and isinstance(shape, list) and 1 <= len(shape) <= 8)
            require(all(integer(size, 1, 131072) for size in shape))
            count = math.prod(shape)
            require(isinstance(values, list) and len(values) == count <= 131072)
            total_bytes += count * (8 if dtype == 'int64' else 4)
            require(total_bytes <= 1048576)
            if dtype == 'int64':
                require(all(integer(x, -(2**53-1), 2**53-1) for x in values))
            else:
                require(all(type(x) in (int, float) and abs(x) <= 3.4028234663852886e38 for x in values))
    elif value['task']=='embedding':
        dimension=value.get('dimension');vectors=value.get('vectors');space=receipt.get('vector_space_id')
        require(integer(dimension,1,4096) and isinstance(vectors,list) and 1<=len(vectors)<=32)
        require(isinstance(space,str) and IDENTITY.fullmatch(space))
        require(all(isinstance(row,list) and len(row)==dimension and all(finite(n) and abs(n)<=3.402823466e38 for n in row) for row in vectors))
    elif value['task']=='scoring':
        scores=value.get('scores');require(isinstance(scores,list) and 1<=len(scores)<=128 and all(finite(n) for n in scores))
        require(type(value.get('higher_is_better')) is bool and isinstance(value.get('meaning'),str))
    else:
        require(isinstance(value.get('text'),str) and len(value['text'].encode('utf-8'))<=262144)
        if value['task']=='generation':
            usage=value.get('usage');require(isinstance(usage,dict) and integer(usage.get('input_tokens'),1,131072) and integer(usage.get('output_tokens'),0,2048))
            require(value.get('finish_reason') in ('stop','length'))
        else:
            require(type(value.get('truncated')) is bool)
            languages=value.get('languages');require(isinstance(languages,list) and 1<=len(languages)<=20 and all(isinstance(x,str) and len(x)<=32 for x in languages))
            previous=0
            for segment in value.get('segments',[]):
                require(isinstance(segment,dict))
                start,end=segment.get('start_seconds'),segment.get('end_seconds')
                require(finite(start) and finite(end) and 0<=start<=end<=600.1 and start>=previous and isinstance(segment.get('text'),str))
                previous=end
    return value

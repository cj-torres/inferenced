import copy
import pytest
from system_inference.appliance.results import validate
from system_inference.protocol import Fault

MID='sha256:'+'a'*64
BASE={'task':'embedding','dimension':2,'vectors':[[1.,0.]],'receipt':{'model_id':MID,'execution_id':'sha256:'+'b'*64,'vector_space_id':'sha256:'+'c'*64,'placement':'cpu'}}

@pytest.mark.parametrize('mutation',[
 lambda v:v['receipt'].update(model_id='sha256:'+'d'*64),
 lambda v:v['receipt'].update(execution_id='bad'),
 lambda v:v['receipt'].update(placement='automatic'),
 lambda v:v.update(dimension=True),lambda v:v.update(vectors=[[float('nan'),0]]),
 lambda v:v.update(vectors=[[True,0]]),lambda v:v.update(vectors=[[1]]),
 lambda v:v.update(vectors=[]),lambda v:v['receipt'].pop('vector_space_id')])
def test_identity_shape_and_nonfinite_substitution(mutation):
 value=copy.deepcopy(BASE);mutation(value)
 with pytest.raises(Fault):validate(value,model_id=MID)

def test_result_and_timed_segments():
 assert validate(copy.deepcopy(BASE),model_id=MID)==BASE
 value={'task':'transcription','text':'words','truncated':False,'languages':['en'],'segments':[{'start_seconds':0,'end_seconds':1,'text':'words'}],'receipt':BASE['receipt']}
 validate(value);value['segments'].append({'start_seconds':.5,'end_seconds':2,'text':'overlap'})
 with pytest.raises(Fault):validate(value)

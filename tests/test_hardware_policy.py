"""Placement decisions with independently specified cost scenarios."""
import pytest
from system_inference.hardware import Device, choose
from system_inference.protocol import Fault
M=1024**2
CPU=Device('cpu','cpu','CPUExecutionProvider','cpu-test','userspace')
GPU=Device('gpu-1','gpu','CUDAExecutionProvider','gpu-test','driver-1',memory_total=4096*M,memory_free=3072*M)
NPU=Device('npu-1','npu','OpenVINOExecutionProvider','npu-test','driver-2',memory_total=2048*M,memory_free=1536*M)
def candidate(d,cost,load=100):
 return {'execution':{'provider':d.provider,'device':{'id':d.id,'type':d.kind,'model':d.model,'driver':d.driver}},'certificate':{'execution_id':d.id},'device_memory_bytes':256*M if d.kind!='cpu' else 0,'performance':{'execution_id':d.id,'load_ms':load,'interactive_p95_ms':cost,'background_p95_ms':cost,'samples':10}}
def decide(entries,**kw):
 return choose(entries,[CPU,GPU,NPU],budgets={'gpu-1':1024*M,'npu-1':1024*M},**kw)[0]['certificate']['execution_id']
def test_auto_uses_measurement_not_device_preference():
 assert decide([candidate(CPU,2),candidate(GPU,12)])=='cpu'
 assert decide([candidate(CPU,12),candidate(GPU,2)])=='gpu-1'
 assert decide([candidate(CPU,12),candidate(GPU,4),candidate(NPU,1)])=='npu-1'
def test_cold_start_and_background_amortization():
 es=[candidate(CPU,10,1),candidate(GPU,1,100)]
 assert decide(es)=='cpu'
 assert decide(es,workload='background')=='gpu-1'
 assert decide(es,sessions={'gpu-1':{'ready':True,'reserved':True,'queued_ms':0}})=='gpu-1'
def test_queue_changes_best_device():
 assert decide([candidate(CPU,5,1),candidate(GPU,1,1)],sessions={'gpu-1':{'ready':True,'reserved':True,'queued_ms':50}})=='cpu'
def test_requirements_and_soft_fallback():
 es=[candidate(CPU,1),candidate(GPU,20)]
 assert decide(es,placement='cpu')=='cpu'
 assert decide(es,placement='accelerator_required')=='gpu-1'
 assert decide(es,placement='accelerator_preferred')=='gpu-1'
 with pytest.raises(Fault) as e:decide(es,device_kind='npu')
 assert e.value.code=='BACKEND_UNAVAILABLE'
 assert choose([es[0]],[CPU],placement='accelerator_preferred')[1]['fallback'] is True
def test_stale_or_missing_measurements_and_drivers():
 good=candidate(CPU,100);bad=candidate(GPU,.1)
 bad['execution']['device']['driver']='different'
 assert decide([good,bad])=='cpu'
 bad=candidate(GPU,.1);bad['performance']['execution_id']='different'
 assert decide([good,bad])=='cpu'
 del bad['performance']
 assert decide([good,bad])=='cpu'
def test_reservations_and_headroom():
 es=[candidate(CPU,10),candidate(GPU,1)]
 assert decide(es,reservations={'gpu-1':1024*M})=='cpu'
 with pytest.raises(Fault) as e:decide(es,placement='accelerator_required',reservations={'gpu-1':1024*M})
 assert e.value.code=='RESOURCE_EXHAUSTED'
 busy=Device('gpu-1','gpu','CUDAExecutionProvider','gpu-test','driver-1',memory_total=4096*M,memory_free=100*M)
 with pytest.raises(Fault):choose([es[1]],[busy],budgets={'gpu-1':1024*M})
 r,_=choose([es[1]],[busy],budgets={'gpu-1':1024*M},reservations={'gpu-1':256*M},sessions={'gpu-1':{'ready':True,'reserved':True,'queued_ms':0}})
 assert r is es[1]

def test_strict_accelerator_requirement_rejects_mixed_graph():
 e=candidate(GPU,1);e['execution']['cpu_graph_fallback']='allow'
 assert decide([e],placement='accelerator_preferred')=='gpu-1'
 with pytest.raises(Fault):decide([e],placement='accelerator_required')

def test_pending_shared_load_does_not_spend_device_memory_twice():
 e=candidate(GPU,1)
 busy=Device('gpu-1','gpu','CUDAExecutionProvider','gpu-test','driver-1',memory_total=4096*M,memory_free=100*M)
 assert choose([e],[busy],budgets={'gpu-1':256*M},reservations={'gpu-1':256*M},sessions={'gpu-1':{'ready':False,'reserved':True,'queued_ms':0}})[0] is e

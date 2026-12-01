import json
from system_inference.measurements import Measurements

def test_cache_is_execution_specific_bounded_and_disposable(tmp_path):
 m=Measurements(tmp_path);eid='sha256:'+'a'*64
 for i in range(80):m.observe(eid,'interactive',i+1)
 m.save();restored=Measurements(tmp_path)
 assert len(restored.records[eid]['interactive'])==64
 entry={'certificate':{'execution_id':eid},'performance':{'interactive_p95_ms':1}}
 assert restored.estimate(entry)['performance']['interactive_p95_ms']==77
 assert entry['performance']['interactive_p95_ms']==1
 other={'certificate':{'execution_id':'sha256:'+'b'*64},'performance':{'interactive_p95_ms':1}}
 assert restored.estimate(other)==other
 (tmp_path/'measurements.json').write_text('{"version":1,"records":{"bad":[]}}')
 corrupt=Measurements(tmp_path)
 assert corrupt.degraded and corrupt.records=={}

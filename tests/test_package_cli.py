import json
from pathlib import Path
from system_inference.appliance import cli


def test_default_hardware_is_not_forced_over_named_preference():
 args=cli.parser().parse_args(['embed','search','--text','hello'])
 request,_=cli.natural(args)
 assert request['schedule']=={}
 explicit=cli.parser().parse_args(['embed','search','--text','hello','--device','auto'])
 assert cli.natural(explicit)[0]['schedule']=={'device':'auto'}


def test_jsonl_records_are_independent_and_identified(tmp_path,monkeypatch,capsys):
 good={'schema_version':1,'model':'search','task':'embedding','input':{'items':[{'parts':[{'type':'text','text':'ordinary text'}]}]}}
 path=tmp_path/'requests.jsonl';path.write_text(json.dumps(good)+'\n{broken\n'+json.dumps(good)+'\n')
 class Fake:
  def __init__(self,*args,**kwargs):pass
  def __enter__(self):return self
  def __exit__(self,*args):pass
 monkeypatch.setattr(cli,'API',Fake)
 seen=[]
 def infer(client,value,base,args):seen.append(value);return {'task':'embedding','from_daemon':True}
 monkeypatch.setattr(cli,'infer_value',infer)
 status=cli.main(['infer','search','--input',str(path),'--jsonl'])
 rows=[json.loads(line) for line in capsys.readouterr().out.splitlines()]
 assert status==2 and len(seen)==2
 assert [row['record'] for row in rows]==[1,2,3] and [row['ok'] for row in rows]==[True,False,True]
 assert all(value==good for value in seen)

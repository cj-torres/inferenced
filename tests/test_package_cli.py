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


def test_prepare_accepts_recipe_id_and_existing_request_file(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from system_inference.appliance.v4 import cli as package_cli

    monkeypatch.setattr(package_cli, 'API', lambda *args, **kwargs: nullcontext(object()))
    monkeypatch.setattr(package_cli, 'Packages', lambda connection: connection)
    requests = []

    def transfer(packages, directory, key, *, request, timeout):
        requests.append(request)
        return {'prepared_id': 'fixture'}

    monkeypatch.setattr(package_cli, 'transfer_local', transfer)
    args = ['prepare', str(tmp_path), '--task', 'scoring', '--recipe']
    assert package_cli.main([*args, 'siglip2-pillow.v1']) == 0
    file = tmp_path / 'request.json'
    file.write_text(json.dumps({'recipe_id': 'siglip2.v1'}))
    assert package_cli.main([*args, str(file)]) == 0
    assert requests == [{'recipe_id': 'siglip2-pillow.v1', 'task': 'scoring'},
                        {'recipe_id': 'siglip2.v1', 'task': 'scoring'}]

import copy,json,socket,struct,subprocess,threading
from pathlib import Path
import pytest
from system_inference.appliance.client import API
from system_inference.protocol import Fault

MID='sha256:'+'a'*64
ROOT=Path(__file__).resolve().parents[1]
VALUE={'task':'embedding','dimension':2,'vectors':[[1.,0.]],'receipt':{'model_id':MID,'execution_id':'sha256:'+'b'*64,'vector_space_id':'sha256:'+'c'*64,'placement':'cpu'}}

class Server:
 def __init__(self,path,mode):
  self.mode=mode;self.path=str(path);self.socket=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);self.socket.bind(self.path);self.socket.listen();self.socket.settimeout(3);self.error=None
  self.thread=threading.Thread(target=self.run,daemon=True);self.thread.start()
 def read(self,c,n):
  data=b''
  while len(data)<n:
   part=c.recv(n-len(data))
   if not part:raise EOFError
   data+=part
  return data
 def run(self):
  try:
   c,_=self.socket.accept()
   with c:
    c.settimeout(3)
    while True:
     request=json.loads(self.read(c,struct.unpack('!I',self.read(c,4))[0]))
     hello=request['method']=='hello';version=1 if hello else 2
     data={'protocol_version':2} if hello else ({'job_id':'j_abcdefghijklmnop','kind':'inference','model_id':MID,'revision':2,'state':'SUCCEEDED'} if request['method']=='job.wait' else copy.deepcopy(VALUE))
     response={'version':version,'request_id':request['request_id'],'ok':True,'server_instance_id':'fixture-epoch',('registry_revision' if hello else 'catalogue_generation'):1,'data':data}
     if request['method']=='job.result':
      if self.mode=='identity':data['receipt']['model_id']='sha256:'+'d'*64
      if self.mode=='shape':data['vectors']=[[1]]
      if self.mode=='boolean':data['vectors']=[[True,0]]
      if self.mode=='nonfinite':data['vectors']=[[float('inf'),0]]
      if self.mode=='epoch':response['server_instance_id']='another-epoch'
      if self.mode=='correlation':response['request_id']='wrong-request'
      if self.mode=='extra':response['unexpected']=True
      if self.mode=='generation':response['catalogue_generation']=-1
     raw=json.dumps(response,separators=(',',':')).encode()
     if request['method']=='job.result' and self.mode=='duplicate':raw=raw.replace(b'"version":2',b'"version":2,"version":2')
     frame=struct.pack('!I',len(raw))+raw
     for i in range(0,len(frame),17):c.sendall(frame[i:i+17])
  except (EOFError,BrokenPipeError,ConnectionResetError):pass
  except Exception as e:self.error=e
  finally:self.socket.close()
 def close(self):
  self.thread.join(4)
  assert not self.thread.is_alive() and self.error is None,self.error

@pytest.fixture(scope='module')
def c_harness(tmp_path_factory):
 out=tmp_path_factory.mktemp('c-package')/'client'
 subprocess.run(['cc','-std=c11','-O1','-g','-fsanitize=address,undefined','-fno-omit-frame-pointer','-no-pie',str(ROOT/'tests/package_client_harness.c'),str(ROOT/'c/system_inference.c'),'-lpthread','-lm','-o',str(out)],check=True)
 return out

@pytest.mark.parametrize('mode',['normal','identity','shape','boolean','nonfinite','epoch','correlation','extra','generation','duplicate'])
@pytest.mark.parametrize('language',['python','c'])
def test_strict_natural_clients(tmp_path,c_harness,mode,language):
 server=Server(tmp_path/'socket',mode)
 try:
  if language=='python':
   with API(server.path) as client:
    if mode=='normal':assert client.wait('j_abcdefghijklmnop',timeout=2)['vectors']==[[1.,0.]]
    else:
     with pytest.raises(Fault):client.wait('j_abcdefghijklmnop',timeout=2)
  else:
   result=subprocess.run([str(c_harness),server.path,MID],capture_output=True,text=True,timeout=4)
   assert 'Sanitizer' not in result.stderr and 'runtime error:' not in result.stderr,result.stderr
   assert result.returncode==(0 if mode=='normal' else 1),(result.stdout,result.stderr)
 finally:server.close()

"""Durable update proposals; final name/default/grant publication is atomic."""
from pathlib import Path
import json,secrets
from ..protocol import Fault
from .catalogue import atomic_json


class Publication:
    def __init__(self,api):
        self.api=api;self.root=Path(api.options['state_dir'])/'proposals';self.root.mkdir(parents=True,exist_ok=True,mode=0o700)

    def publish(self,uid,recipe,model,job):
        if job.metadata.get('publish_mode')!='preview':return self.api.catalogue.commit(uid,recipe['name'],model,defaults=recipe.get('defaults'))
        token=job.metadata.get('proposal_id') or 'p_'+secrets.token_hex(16)
        if len(list(self.root.glob('p_*.json')))>=128 and not (self.root/(token+'.json')).exists():raise Fault('RESOURCE_EXHAUSTED','Update proposal quota exceeded')
        value={'proposal_id':token,'uid':uid,'name':recipe['name'],'model':model,'defaults':recipe.get('defaults'),
               'previous_model_id':job.metadata['previous_model_id'],'prepared_generation':self.api.catalogue.generation,'activated':False}
        atomic_json(self.root/(token+'.json'),value)
        return {'proposal_id':token,'name':recipe['name'],'model_id':model['model_id'],'previous_model_id':value['previous_model_id'],'catalogue_generation':value['prepared_generation'],'validated':True,'activated':False,'vector_space_id':model.get('vector_space_id')}

    def activate(self,uid,token,expected):
        if not isinstance(token,str) or len(token)!=34 or not token.startswith('p_') or any(c not in '0123456789abcdef' for c in token[2:]):raise Fault('STALE_HANDLE','Proposal unavailable')
        path=self.root/(token+'.json')
        if not path.is_file() or path.is_symlink() or path.stat().st_size>8*1024**2:raise Fault('STALE_HANDLE','Proposal unavailable')
        value=json.loads(path.read_text())
        if value['uid']!=uid:raise Fault('STALE_HANDLE','Proposal unavailable')
        current=self.api.model(uid,value['name'])
        if current['model_id']==value['model']['model_id'] and (value['defaults'] is None or self.api.catalogue.document.get('name_defaults',{}).get(value['name'])==value['defaults']):
            return {'activated':True,'idempotent':True,'name':value['name'],'model_id':current['model_id'],'catalogue_generation':self.api.catalogue.generation}
        if current['model_id']!=value['previous_model_id']:raise Fault('NAME_CONFLICT','Name changed since this proposal was prepared')
        result=self.api.catalogue.commit(uid,value['name'],value['model'],expected=expected,replace=True,defaults=value['defaults'])
        value['activated']=True;atomic_json(path,value)
        return {**result,'activated':True,'proposal_id':token}

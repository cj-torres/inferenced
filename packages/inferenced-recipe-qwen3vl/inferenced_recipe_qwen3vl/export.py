"""Trusted Qwen3-VL export with every DeepStack path and explicit KV caches.

A bounded square visual profile is exported at 256 pixels. Decoder groups
retain all original layers, weights, rotary positions and residual additions.
Groups keep each ONNX protobuf below two GiB without changing computation.
"""
from pathlib import Path
import argparse
import json
from system_inference.registry import hash_file
from system_inference.appliance.catalogue import atomic_json
from system_inference.appliance.source_receipt import verify_receipt


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True)
    p.add_argument('--task',choices=['embedding','generation'],required=True);args=p.parse_args(argv)
    import torch,transformers
    from transformers import Qwen3VLForConditionalGeneration
    torch.set_num_threads(4)
    source=Path(args.source);out=Path(args.output);graphs=out/'onnx';graphs.mkdir(parents=True,exist_ok=True)
    receipt=verify_receipt(source)
    model=Qwen3VLForConditionalGeneration.from_pretrained(source,local_files_only=True,trust_remote_code=False,dtype=torch.float32,attn_implementation='eager').eval()
    language=model.model.language_model
    class Visual(torch.nn.Module):
        def __init__(self):super().__init__();self.visual=model.model.visual
        def forward(self,pixel_values):
            value=self.visual(pixel_values,grid_thw=torch.tensor([[1,16,16]],dtype=torch.int64))
            return (value.pooler_output,*value.deepstack_features)
    class Embedding(torch.nn.Module):
        def __init__(self):super().__init__();self.embed=language.embed_tokens;self.rotary=language.rotary_emb
        def forward(self,input_ids,position_ids):
            hidden=self.embed(input_ids);cos,sin=self.rotary(hidden,position_ids)
            return hidden,cos,sin
    class Cache:
        def __init__(self,past):self.past=past;self.present=[]
        def update(self,key,value,index):
            local=len(self.present)
            key=torch.cat((self.past[local],key),dim=2);value=torch.cat((self.past[local+1],value),dim=2)
            self.present.extend((key,value));return key,value
    class Group(torch.nn.Module):
        def __init__(self,start):super().__init__();self.layers=torch.nn.ModuleList(language.layers[start:start+4]);self.start=start
        def forward(self,hidden_states,rotary_cos,rotary_sin,attention_mask,*values):
            deep=values[:3] if self.start==0 else ();cache=Cache(values[3:] if self.start==0 else values)
            for i,layer in enumerate(self.layers):
                hidden_states=layer(hidden_states,position_embeddings=(rotary_cos,rotary_sin),attention_mask=attention_mask,past_key_values=cache,use_cache=True)
                if i<len(deep):hidden_states=hidden_states+deep[i]
            return (hidden_states,*cache.present)
    class Output(torch.nn.Module):
        def __init__(self):super().__init__();self.norm=language.norm;self.head=model.lm_head if args.task=='generation' else None
        def forward(self,hidden_states):
            hidden=self.norm(hidden_states[:,-1:,:])
            return (hidden,self.head(hidden)) if self.head is not None else hidden
    def export(module,inputs,name,ins,outs,dynamic=None):
        torch.onnx.export(module.eval(),inputs,str(graphs/(name+'.onnx')),dynamo=False,opset_version=18,input_names=ins,output_names=outs,dynamic_axes=dynamic or {})
        print(json.dumps({'exported_role':name}),flush=True)
    export(Visual(),(torch.zeros((256,1536)),),'vision',['pixel_values'],['visual_embeddings','deepstack_0','deepstack_1','deepstack_2'])
    export(Embedding(),(torch.zeros((1,3),dtype=torch.int64),torch.zeros((3,1,3),dtype=torch.int64)),
           'embedding',['input_ids','position_ids'],['hidden_states','rotary_cos','rotary_sin'],
           {'input_ids':{1:'sequence'},'position_ids':{2:'sequence'},**{n:{1:'sequence'} for n in ('hidden_states','rotary_cos','rotary_sin')}})
    for start in range(0,28,4):
        ins=['hidden_states','rotary_cos','rotary_sin','attention_mask']
        inputs=(torch.zeros((1,3,2048)),torch.zeros((1,3,128)),torch.zeros((1,3,128)),torch.zeros((1,1,3,5)))
        dynamic={n:{1:'sequence'} for n in ins[:3]};dynamic['attention_mask']={2:'sequence',3:'total_sequence'}
        if start==0:
            ins += [f'deepstack_{i}' for i in range(3)];inputs += tuple(torch.zeros((1,3,2048)) for i in range(3))
            dynamic.update({f'deepstack_{i}':{1:'sequence'} for i in range(3)})
        names=[f'past_{i}_{kind}' for i in range(start,start+4) for kind in ('key','value')]
        ins+=names;inputs+=tuple(torch.zeros((1,8,2,128)) for name in names)
        outs=['output_hidden',*[n.replace('past_','present_') for n in names]]
        dynamic.update({n:{2:'past_sequence'} for n in names});dynamic.update({n:{2:'total_sequence'} for n in outs[1:]});dynamic['output_hidden']={1:'sequence'}
        export(Group(start),inputs,f'decoder_{start//4}',ins,outs,dynamic)
    export(Output(),(torch.zeros((1,3,2048)),),'output',['hidden_states'],['last_hidden']+(['logits'] if args.task=='generation' else []),{'hidden_states':{1:'sequence'}})
    files=[{'path':str(path.relative_to(out)),'size':path.stat().st_size,'sha256':hash_file(path)} for path in sorted(graphs.rglob('*')) if path.is_file()]
    atomic_json(out/'acquisition.json',{'version':1,'repository':receipt['repository'],'revision':receipt['revision'],'files':files,'state':'EXPORTED_NOT_CERTIFIED',
        'exporter':{'recipe':'qwen3vl.fp32.groups.v1','torch':torch.__version__,'transformers':transformers.__version__,'script_sha256':hash_file(__file__)}})
    print(json.dumps({'exported':True,'files':len(files),'bytes':sum(f['size'] for f in files)}),flush=True)


if __name__=='__main__':main()

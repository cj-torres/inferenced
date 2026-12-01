"""Fixed, reviewed ONNX export recipes for supported source checkpoints."""
from pathlib import Path
import argparse
import json
from system_inference.registry import hash_file
from system_inference.appliance.catalogue import atomic_json
from system_inference.appliance.source_receipt import verify_receipt


def main(argv=None):
    parser=argparse.ArgumentParser();parser.add_argument('kind',choices=['siglip2']);parser.add_argument('--source',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args(argv)
    import torch,transformers
    from transformers import AutoModel
    torch.set_num_threads(4)
    source=Path(args.source);output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    receipt=verify_receipt(source)
    model=AutoModel.from_pretrained(source,local_files_only=True,trust_remote_code=False,dtype=torch.float32,attn_implementation='eager').eval()
    class Export(torch.nn.Module):
        def __init__(self,network):super().__init__();self.network=network
        def forward(self,input_ids,pixel_values):
            # SigLIP attends to its fixed padding tokens. An explicit all-zero
            # additive mask preserves that behavior and avoids tracing the
            # Transformers dynamic mask factory's Python scalar conversion.
            mask=torch.zeros((input_ids.shape[0],1,64,64),dtype=torch.float32,device=input_ids.device)
            result=self.network(input_ids=input_ids,pixel_values=pixel_values,attention_mask=mask)
            return result.text_embeds,result.image_embeds,result.logits_per_text
    graph=output/'onnx/model.onnx';graph.parent.mkdir(exist_ok=True)
    inputs=(torch.zeros((2,64),dtype=torch.int64),torch.zeros((2,3,224,224),dtype=torch.float32))
    torch.onnx.export(Export(model),inputs,str(graph),opset_version=18,dynamo=False,
        input_names=['input_ids','pixel_values'],output_names=['text_embeds','image_embeds','logits_per_text'],
        dynamic_axes={'input_ids':{0:'text_batch'},'pixel_values':{0:'image_batch'},'text_embeds':{0:'text_batch'},'image_embeds':{0:'image_batch'},'logits_per_text':{0:'text_batch',1:'image_batch'}})
    files=[{'path':str(p.relative_to(output)),'size':p.stat().st_size,'sha256':hash_file(p)} for p in sorted((output/'onnx').rglob('*')) if p.is_file()]
    atomic_json(output/'acquisition.json',{'version':1,'repository':receipt['repository'],'revision':receipt['revision'],'files':files,'state':'EXPORTED_NOT_CERTIFIED',
        'exporter':{'recipe':'siglip2.fp32.v1','torch':torch.__version__,'transformers':transformers.__version__,'script_sha256':hash_file(__file__)}})
    print(json.dumps({'exported':True,'graphs':len(files),'bytes':sum(f['size'] for f in files)}),flush=True)


if __name__=='__main__':main()

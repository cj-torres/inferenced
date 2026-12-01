"""Offline fixed-resolution ONNX export for reviewed visual classification and representation models."""
import argparse
from pathlib import Path
from system_inference.appliance.catalogue import atomic_json
from system_inference.appliance.onnx_parameters import bind_parameters
from system_inference.appliance.source_receipt import verify_receipt
from system_inference.appliance.visual_models import IMAGE_PROFILES,check
from system_inference.registry import hash_file


def load(kind,source,export=False):
    import torch
    from transformers import Dinov2Model, ViTForImageClassification
    receipt=verify_receipt(source)
    check(kind,{f['path']:f['sha256'] for f in receipt['files']})
    model_class=ViTForImageClassification if kind=='vit-imagenet' else Dinov2Model
    extra={'attn_implementation':'eager'} if export else {}
    return receipt,model_class.from_pretrained(str(source),local_files_only=True,trust_remote_code=False,
                                               use_safetensors=True,dtype=torch.float32,**extra).eval()


def main(argv=None):
    import torch,transformers
    parser=argparse.ArgumentParser()
    parser.add_argument('kind',choices=IMAGE_PROFILES)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    torch.set_num_threads(3)
    receipt,model=load(args.kind,args.source,True)

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder=model

        def forward(self,pixel_values):
            result=self.encoder(pixel_values=pixel_values)
            if args.kind=='vit-imagenet':
                return result.logits
            return torch.nn.functional.normalize(result.pooler_output,dim=-1)

    tower=Encoder().eval(); graph=args.output/'onnx/image.onnx';graph.parent.mkdir(parents=True,exist_ok=True)
    torch.onnx.export(tower,(torch.zeros((1,3,224,224)),),str(graph),opset_version=17,dynamo=False,export_params=False,
                      do_constant_folding=False,input_names=['pixel_values'],output_names=['features'])
    bind_parameters(graph,tower.state_dict(),['pixel_values'],'image.weights')
    files=[{'path':str(p.relative_to(args.output)), 'size':p.stat().st_size, 'sha256':hash_file(p)}
           for p in sorted(graph.parent.iterdir()) if p.is_file()]
    atomic_json(args.output/'acquisition.json',{'version':1,'repository':receipt['repository'],'revision':receipt['revision'],
        'files':files,'state':'EXPORTED_NOT_CERTIFIED','exporter':{'recipe':args.kind+'.fp32.v1','torch':torch.__version__,
        'transformers':transformers.__version__,'script_sha256':hash_file(__file__)}})


if __name__=='__main__':
    main()

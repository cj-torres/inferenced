"""Export independent CPU image and text towers from a reviewed CLIP checkpoint."""
import argparse
from pathlib import Path

from system_inference.appliance.catalogue import atomic_json
from system_inference.appliance.visual_models import PROFILES
from system_inference.appliance.onnx_parameters import bind_parameters
from system_inference.registry import hash_file
from .clip_source import load


def main(argv=None):
    import torch
    import transformers

    parser=argparse.ArgumentParser()
    parser.add_argument('kind', choices=PROFILES)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args=parser.parse_args(argv)
    torch.set_num_threads(3)
    receipt, model=load(args.kind,args.source,export=True)

    class Text(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder=model.text_model
            self.project=model.text_projection

        def forward(self, input_ids):
            # Right padding follows the first EOT and cannot alter its causal state.
            causal=torch.full((1,1,77,77),torch.finfo(torch.float32).min,device=input_ids.device).triu(1)
            projected=self.project(self.encoder(input_ids=input_ids,attention_mask=causal).pooler_output)
            return torch.nn.functional.normalize(projected,dim=-1)

    class Vision(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder=model.vision_model
            self.project=model.visual_projection
            self.log_scale=model.logit_scale

        def forward(self, pixel_values):
            projected=self.project(self.encoder(pixel_values=pixel_values).pooler_output)
            return torch.nn.functional.normalize(projected,dim=-1),self.log_scale.exp()

    graphs=args.output/'onnx'
    graphs.mkdir(parents=True,exist_ok=True)
    for tower,name,inputs,fields,outputs in [
        (Text(),'text',(torch.tensor([[49406,123,49407]+[49407]*74]),),['input_ids'],['embedding']),
        (Vision(),'image',(torch.zeros((1,3,224,224)),),['pixel_values'],['embedding','logit_scale']),
    ]:
        tower.eval(); graph=graphs/(name+'.onnx')
        torch.onnx.export(tower,inputs,str(graph),opset_version=17,dynamo=False,export_params=False,
                          do_constant_folding=False,input_names=fields,output_names=outputs)
        bind_parameters(graph,tower.state_dict(),fields,name+'.weights')
    files=[{'path':str(p.relative_to(args.output)),'size':p.stat().st_size,'sha256':hash_file(p)}
           for p in sorted(graphs.iterdir()) if p.is_file()]
    atomic_json(args.output/'acquisition.json',{'version':1,'repository':receipt['repository'],'revision':receipt['revision'],
        'files':files,'state':'EXPORTED_NOT_CERTIFIED','exporter':{'recipe':args.kind+'.fp32.v1',
        'torch':torch.__version__,'transformers':transformers.__version__,'script_sha256':hash_file(__file__)}})


if __name__ == '__main__':
    main()

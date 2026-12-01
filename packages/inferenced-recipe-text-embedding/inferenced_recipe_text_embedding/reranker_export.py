"""Export a dynamic pairwise classifier with a streamed external parameter file."""
import argparse
import json
from pathlib import Path

from system_inference.appliance.onnx_parameters import bind_parameters
from system_inference.appliance.catalogue import atomic_json
from system_inference.appliance.source_receipt import verify_receipt
from system_inference.appliance.text_rerankers import BGE, KINDS, verify_source
from system_inference.registry import hash_file


def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('kind',choices=KINDS)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    receipt=verify_receipt(args.source)
    verify_source(args.kind, json.loads((args.source/'config.json').read_text()), {f['path']:f for f in receipt['files']})
    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification

    torch.set_num_threads(3)
    native=AutoModelForSequenceClassification.from_pretrained(args.source,local_files_only=True,trust_remote_code=False,
                dtype=torch.float32,attn_implementation='eager').eval()

    class Classifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.network=native

        def forward(self, input_ids, attention_mask, token_type_ids=None):
            additive=(1-attention_mask[:,None,None,:].float())*torch.finfo(torch.float32).min
            return self.network(input_ids=input_ids,attention_mask=additive,token_type_ids=token_type_ids,return_dict=False)[0]

    module=Classifier().eval()
    ids=torch.tensor([[3,4,5,6,7,8],[3,4,5,6,1,1]])
    feeds=(ids,torch.tensor([[1,1,1,1,1,1],[1,1,1,1,0,0]]))
    columns=['input_ids','attention_mask']
    if args.kind!=BGE:
        columns.append('token_type_ids')
        feeds=(*feeds,torch.zeros_like(ids))
    graph=args.output/'onnx/model.onnx'
    graph.parent.mkdir(parents=True,exist_ok=True)
    torch.onnx.export(module,feeds,str(graph),input_names=columns,output_names=['logits'],
                      dynamic_axes={**{k:{0:'batch',1:'sequence'} for k in columns},'logits':{0:'batch'}},
                      opset_version=17,dynamo=False,export_params=False,do_constant_folding=False)
    bind_parameters(graph,module.state_dict(),columns,'parameters.bin')
    assets=[{'path':p.relative_to(args.output).as_posix(),'size':p.stat().st_size,'sha256':hash_file(p)}
            for p in [graph,graph.with_name('parameters.bin')]]
    atomic_json(args.output/'acquisition.json',{'version':1,'repository':receipt['repository'],'revision':receipt['revision'],
                'files':assets,'state':'EXPORTED_NOT_CERTIFIED','exporter':{'recipe':args.kind+'.fp32.v1',
                'script_sha256':hash_file(__file__),'torch':torch.__version__,'transformers':transformers.__version__}})


if __name__ == '__main__':
    main()

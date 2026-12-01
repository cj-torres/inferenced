"""Whisper encoder, prefill and cached decode export with explicit cache tensors."""
from pathlib import Path
import argparse
import json
from system_inference.registry import hash_file
from system_inference.appliance.catalogue import atomic_json
from system_inference.appliance.source_receipt import verify_receipt


def main(argv=None):
    parser=argparse.ArgumentParser();parser.add_argument('--source',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args(argv)
    import torch,transformers
    from transformers import WhisperForConditionalGeneration
    from transformers.cache_utils import EncoderDecoderCache
    torch.set_num_threads(4)
    source=Path(args.source);output=Path(args.output);graphs=output/'onnx';graphs.mkdir(parents=True,exist_ok=True)
    receipt=verify_receipt(source)
    from system_inference.appliance.whisper_models import CT2, kind_for
    config=json.loads((source/'config.json').read_text())
    if kind_for(config) == CT2:
        from .ct2_weights import recover
        model = recover(source)
        config = model.config.to_dict()
    else:
        model=WhisperForConditionalGeneration.from_pretrained(source,local_files_only=True,trust_remote_code=False,dtype=torch.float32,attn_implementation='eager').eval()
    layers=config['decoder_layers']
    heads=config['decoder_attention_heads']
    width=config['d_model']
    frames=config['max_source_positions']
    class Encoder(torch.nn.Module):
        def __init__(self):super().__init__();self.encoder=model.model.encoder
        def forward(self,input_features):return self.encoder(input_features).last_hidden_state
    class Decoder(torch.nn.Module):
        def __init__(self,cached):super().__init__();self.decoder=model.model.decoder;self.projection=model.proj_out;self.cached=cached
        def forward(self,input_ids,encoder_hidden_states,*past):
            previous=past[0].shape[2] if self.cached else 0
            cache=EncoderDecoderCache(tuple(tuple(past[i*4+j] for j in range(4)) for i in range(layers))) if self.cached else None
            query=input_ids.shape[1];total=previous+query
            qpos=torch.arange(query,device=input_ids.device)+previous
            kpos=torch.arange(total,device=input_ids.device)
            mask=torch.where(kpos[None,:]<=qpos[:,None],0.,torch.finfo(torch.float32).min)[None,None]
            result=self.decoder(input_ids=input_ids,encoder_hidden_states=encoder_hidden_states,attention_mask=mask,
                position_ids=qpos[None],past_key_values=cache,use_cache=True)
            values=[]
            for i in range(layers):
                sa=result.past_key_values.self_attention_cache.layers[i];ca=result.past_key_values.cross_attention_cache.layers[i]
                values.extend((sa.keys,sa.values,ca.keys,ca.values))
            return (self.projection(result.last_hidden_state),*values)
    features=torch.zeros((1,config['num_mel_bins'],2 * frames),dtype=torch.float32)
    # The encoder has a fixed 30-second feature shape. Dynamo stores external
    # tensors directly, avoiding protobuf's two-gigabyte graph serialization cap.
    torch.onnx.export(Encoder().eval(),(features,),str(graphs/'encoder_model.onnx'),dynamo=True,opset_version=18,
                      input_names=['input_features'],output_names=['last_hidden_state'],external_data=True)
    hidden=torch.zeros((1,frames,width),dtype=torch.float32)
    names=[f'past_key_values.{i}.{kind}.{kv}' for i in range(layers) for kind in ('decoder','encoder') for kv in ('key','value')]
    outputs=['logits',*[name.replace('past_key_values.','present.') for name in names]]
    for cached in (False,True):
        inputs=(torch.zeros((1,1 if cached else 4),dtype=torch.int64),hidden)
        if cached:inputs+=tuple(torch.zeros((1,heads,3 if '.decoder.' in name else frames,width//heads),dtype=torch.float32) for name in names)
        ins=['input_ids','encoder_hidden_states']+(names if cached else [])
        dynamic={'input_ids':{1:'decoder_sequence_length'},'logits':{1:'decoder_sequence_length'}}
        if cached:
            for name in names:
                if '.decoder.' in name:dynamic[name]={2:'past_sequence_length'}
        for name in outputs[1:]:
            if '.decoder.' in name:dynamic[name]={2:'total_sequence_length'}
        torch.onnx.export(Decoder(cached).eval(),inputs,str(graphs/('decoder_cached.onnx' if cached else 'decoder_prefill.onnx')),
            dynamo=False,opset_version=18,input_names=ins,output_names=outputs,dynamic_axes=dynamic)
    files=[{'path':str(p.relative_to(output)),'size':p.stat().st_size,'sha256':hash_file(p)} for p in sorted(graphs.rglob('*')) if p.is_file()]
    atomic_json(output/'acquisition.json',{'version':1,'repository':receipt['repository'],'revision':receipt['revision'],'files':files,'state':'EXPORTED_NOT_CERTIFIED',
        'exporter':{'recipe':'whisper.fp32.v1','torch':torch.__version__,'transformers':transformers.__version__,'script_sha256':hash_file(__file__)}})
    print(json.dumps({'exported':True,'files':len(files),'bytes':sum(f['size'] for f in files)}),flush=True)


if __name__=='__main__':main()

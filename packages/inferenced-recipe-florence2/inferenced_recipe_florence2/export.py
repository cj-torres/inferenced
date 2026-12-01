"""Export Florence image-conditioned caption encoder and greedy decoder graphs."""
import argparse
from pathlib import Path
from system_inference.appliance.catalogue import atomic_json
from system_inference.appliance.onnx_export import export_with_weights
from system_inference.appliance.source_receipt import verify_receipt
from system_inference.registry import hash_file
from .source import load


def export(source, output):
    import torch
    from transformers import PreTrainedTokenizerFast
    from .reference import PROMPT

    class Encoder(torch.nn.Module):
        def __init__(self, model, ids):
            super().__init__()
            self.vision = model.model.vision_tower
            self.projector = model.model.multi_modal_projector
            self.encoder = model.model.language_model.encoder
            # A fixed prompt has a fixed native embedding, so the encoder graph
            # can avoid embedding and storing a full vocabulary a second time.
            self.register_buffer('caption_prompt', model.get_input_embeddings()(ids).detach())

        def forward(self, pixel_values):
            image = self.projector(self.vision(pixel_values).last_hidden_state)
            merged = torch.cat((image,self.caption_prompt), dim=1)
            attention = merged.new_zeros((1,1,1,merged.shape[1]))
            return self.encoder(inputs_embeds=merged, attention_mask=attention).last_hidden_state

    class Decoder(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.decoder = model.model.language_model.decoder
            self.head = model.lm_head
            mask = torch.full((48,48), torch.finfo(torch.float32).min).triu(1)
            self.register_buffer('causal', mask[None,None])

        def forward(self, decoder_ids, encoder_states, position):
            row = self.decoder(input_ids=decoder_ids, encoder_hidden_states=encoder_states,
                               attention_mask=self.causal, encoder_attention_mask=encoder_states.new_zeros(
                                   (1,1,1,encoder_states.shape[1])), use_cache=False).last_hidden_state
            return self.head(torch.index_select(row,1,position))[0,0]

    model = load(source)
    torch.set_num_threads(2)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(source,local_files_only=True)
    prompt = tokenizer(PROMPT,return_tensors='pt').input_ids
    for tower in ('encoder','decoder'):
        (output/'onnx'/tower).mkdir(parents=True,exist_ok=True)
    image = torch.zeros(1,3,768,768)
    export_with_weights(Encoder(model,prompt).eval(), (image,), ['pixel_values'], 'encoder_states', output/'onnx/encoder')
    decoder_ids = torch.ones(1,48,dtype=torch.long); decoder_ids[0,:2] = torch.tensor([2,0])
    hidden = torch.zeros(1,577+prompt.shape[1],768)
    export_with_weights(Decoder(model).eval(), (decoder_ids,hidden,torch.tensor([1])),
                        ['decoder_ids','encoder_states','position'], 'logits', output/'onnx/decoder')


def main(argv=None):
    import torch, transformers
    from system_inference.appliance import florence
    p = argparse.ArgumentParser()
    p.add_argument('kind',choices=[florence.KIND])
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args = p.parse_args(argv)
    receipt = verify_receipt(args.source)
    florence.check_files({f['path']:f['sha256'] for f in receipt['files']})
    torch.set_num_threads(2)
    export(args.source,args.output)
    files = [{'path':n, 'size':(args.output/n).stat().st_size, 'sha256':hash_file(args.output/n)}
             for n in sorted(florence.EXPORT_FILES)]
    atomic_json(args.output/'acquisition.json', {
        'version':1,'repository':receipt['repository'],'revision':receipt['revision'],
        'state':'EXPORTED_NOT_CERTIFIED','files':files,
        'exporter':{'recipe':args.kind+'.fp32.v1','script_sha256':hash_file(__file__),
                    'torch':torch.__version__,'transformers':transformers.__version__},
    })


if __name__ == '__main__':
    main()

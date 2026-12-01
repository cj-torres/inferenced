"""Export the transformer encoder and masked-position head with sealed FP32 weights."""
import argparse
from pathlib import Path

from system_inference.appliance.catalogue import atomic_json
from system_inference.appliance.masked_lm import CHECKPOINTS, GENERATOR, check_files
from system_inference.appliance.source_receipt import verify_receipt
from system_inference.registry import hash_file


def load_native(source):
    import torch
    from transformers import AutoModelForMaskedLM

    model, info = AutoModelForMaskedLM.from_pretrained(
        source, dtype=torch.float32, local_files_only=True, trust_remote_code=False,
        attn_implementation='eager', output_loading_info=True,
    )
    if info['missing_keys'] or info['mismatched_keys']:
        raise ValueError('The native checkpoint does not supply the complete masked language head')
    return model.eval()


def export_graph(native, folder, pad_id):
    import torch
    from system_inference.appliance.onnx_export import export_with_weights

    class MaskPosition(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask, position):
            model = self.model
            additive = (1 - attention_mask[:, None, None, :].float()) * torch.finfo(torch.float32).min
            hidden = model.base_model(input_ids=input_ids, attention_mask=additive, return_dict=False)[0]
            selected = torch.index_select(hidden, 1, position)
            if model.config.model_type == 'bert':
                return model.cls(selected)[0, 0]
            if model.config.model_type == 'distilbert':
                features = model.activation(model.vocab_transform(selected))
                return model.vocab_projector(model.vocab_layer_norm(features))[0, 0]
            return model.lm_head(selected)[0, 0]

    wrapper = MaskPosition(native).eval()
    ids = torch.full((1, 128), pad_id, dtype=torch.long)
    ids[:, :6] = torch.tensor([5, 7, 11, 13, 17, 19])
    feeds = ids, (ids != pad_id).long(), torch.tensor([2])
    names = ['input_ids', 'attention_mask', 'position']
    export_with_weights(wrapper, feeds, names, 'mask_logits', folder)


def main(argv=None):
    import torch
    import transformers

    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=CHECKPOINTS)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    source = verify_receipt(args.source)
    check_files(args.kind, {f['path']: f['sha256'] for f in source['files']})
    torch.set_num_threads(2)
    folder = args.output / 'onnx'
    folder.mkdir(parents=True, exist_ok=True)
    if args.kind == GENERATOR:
        from system_inference.appliance.onnx_export import export_with_weights
        from .deberta_generator import load_generator
        ids = torch.full((1,128), 7, dtype=torch.long)
        export_with_weights(load_generator(args.source), (ids, torch.ones_like(ids), torch.tensor([4])),
                            ['input_ids','attention_mask','position'], 'mask_logits', folder)
    else:
        model = load_native(args.source)
        export_graph(model, folder, model.config.pad_token_id)
    records = [{'path': 'onnx/' + name, 'size': (folder / name).stat().st_size,
                'sha256': hash_file(folder / name)} for name in ('model.onnx', 'weights.bin')]
    atomic_json(args.output / 'acquisition.json', {
        'version': 1, 'repository': source['repository'], 'revision': source['revision'],
        'state': 'EXPORTED_NOT_CERTIFIED', 'files': records,
        'exporter': {'recipe': args.kind + '.fp32.v1', 'script_sha256': hash_file(__file__),
                     'torch': torch.__version__, 'transformers': transformers.__version__},
    })


if __name__ == '__main__':
    main()

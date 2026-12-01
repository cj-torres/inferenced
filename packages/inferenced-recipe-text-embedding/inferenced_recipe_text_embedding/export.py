"""Export the reviewed BERT encoder with dynamic batch and token dimensions."""
import argparse
import json
from pathlib import Path
import shutil

from system_inference.appliance.catalogue import atomic_json
from system_inference.appliance.source_receipt import verify_receipt
from system_inference.appliance.text_encoders import KINDS, check_assets, check_layout, check_weights, encoder_kind, layout_files, published_graphs, weight_file
from system_inference.registry import hash_file


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=KINDS)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    receipt = verify_receipt(args.source)
    config = json.loads((args.source / 'config.json').read_text())
    if encoder_kind(config, args.kind + '.v1') != args.kind:
        raise ValueError('The requested export differs from the source architecture')
    check_layout(args.kind, *(json.loads((args.source / path).read_text()) for path in layout_files(args.kind)))
    if weight_file(args.kind):
        weights = next(item for item in receipt['files'] if item['path'] == weight_file(args.kind))
        check_weights(args.kind, weights['sha256'])
    records = {item['path']: item for item in receipt['files']}
    check_assets(args.kind, {name: item['sha256'] for name, item in records.items()})
    if published_graphs(args.kind):
        graphs = []
        for name in published_graphs(args.kind):
            target = args.output / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(args.source / name, target)
            graphs.append(records[name])
        atomic_json(args.output / 'acquisition.json', {
            'version': 1, 'repository': receipt['repository'], 'revision': receipt['revision'],
            'files': graphs, 'state': 'EXPORTED_NOT_CERTIFIED',
            'exporter': {'recipe': args.kind + '.fp32.v1', 'implementation': 'verified_upstream_onnx',
                         'script_sha256': hash_file(__file__)},
        })
        print(json.dumps({'upstream_graph_verified': True, 'files': len(graphs)}), flush=True)
        return

    import torch
    import transformers
    from transformers import AutoModel

    torch.set_num_threads(4)
    native = AutoModel.from_pretrained(args.source, local_files_only=True, trust_remote_code=False, weights_only=True,
                                       use_safetensors=weight_file(args.kind) == 'model.safetensors',
                                       dtype=torch.float32, attn_implementation='eager').eval()

    class Encoder(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask, token_type_ids):
            # Pass an additive broadcast mask so tracing preserves the padding
            # boundary even when future requests have different sequence lengths.
            additive = (1 - attention_mask[:, None, None, :].float()) * torch.finfo(torch.float32).min
            return self.model(input_ids=input_ids, attention_mask=additive,
                              token_type_ids=token_type_ids, return_dict=False)[0]

    class ModernBertEncoder(Encoder):
        def forward(self, input_ids, attention_mask):
            # ModernBERT alternates local bidirectional attention with full
            # attention. Build both additive masks from the dynamic sequence.
            positions = torch.arange(input_ids.shape[1], device=input_ids.device)
            local = (positions[:, None] - positions[None, :]).abs() <= self.model.config.sliding_window
            keys = attention_mask[:, None, None, :].bool()
            minimum = torch.finfo(torch.float32).min
            masks = {'full_attention': (~keys).float() * minimum,
                     'sliding_attention': (~(keys & local)).float() * minimum}
            return self.model(input_ids=input_ids, attention_mask=masks, return_dict=False)[0]

    ids = torch.tensor([[101, 2023, 2003, 1037, 3231, 102], [101, 3231, 102, 0, 0, 0]])
    feeds = (ids, (ids != 0).long(), torch.zeros_like(ids))
    fields = ['input_ids', 'attention_mask', 'token_type_ids']
    wrapper = Encoder(native)
    if args.kind == 'granite-english-r2':
        wrapper = ModernBertEncoder(native)
        feeds, fields = feeds[:2], fields[:2]
    graph = args.output / 'onnx' / 'model.onnx'
    graph.parent.mkdir(parents=True, exist_ok=True)
    if args.kind == 'qwen3-embedding-06b':
        from .causal_export import export
        export(native, graph.parent)
        assets = [graph, graph.parent / 'weights.bin']
    else:
        torch.onnx.export(
            wrapper.eval(), feeds, str(graph), input_names=fields, output_names=['last_hidden_state'],
            dynamic_axes={key: {0: 'batch', 1: 'sequence'} for key in [*fields, 'last_hidden_state']},
            opset_version=17, dynamo=False, external_data=False,
        )
        assets = [graph]
    files = [{'path': path.relative_to(args.output).as_posix(), 'size': path.stat().st_size, 'sha256': hash_file(path)}
             for path in assets]
    atomic_json(args.output / 'acquisition.json', {
        'version': 1, 'repository': receipt['repository'], 'revision': receipt['revision'],
        'files': files, 'state': 'EXPORTED_NOT_CERTIFIED',
        'exporter': {'recipe': args.kind + '.fp32.v1', 'script_sha256': hash_file(__file__),
                     'torch': torch.__version__, 'transformers': transformers.__version__},
    })
    print(json.dumps({'exported': True, 'graphs': 1, 'bytes': sum(file['size'] for file in files)}), flush=True)


if __name__ == '__main__':
    main()

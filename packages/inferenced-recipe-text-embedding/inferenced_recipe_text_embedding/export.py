"""Export the reviewed BERT encoder with dynamic batch and token dimensions."""
import argparse
import json
from pathlib import Path

from system_inference.appliance.catalogue import atomic_json
from system_inference.appliance.source_receipt import verify_receipt
from system_inference.appliance.text_encoders import KINDS, LAYOUT_FILES, check_layout, check_weights, encoder_kind
from system_inference.registry import hash_file


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=KINDS)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    receipt = verify_receipt(args.source)
    config = json.loads((args.source / 'config.json').read_text())
    if encoder_kind(config) != args.kind:
        raise ValueError('The requested export differs from the source architecture')
    check_layout(args.kind, *(json.loads((args.source / path).read_text()) for path in LAYOUT_FILES))
    weights = next(item for item in receipt['files'] if item['path'] == 'model.safetensors')
    check_weights(args.kind, weights['sha256'])

    import torch
    import transformers
    from transformers import AutoModel

    torch.set_num_threads(4)
    native = AutoModel.from_pretrained(args.source, local_files_only=True, trust_remote_code=False,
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

    ids = torch.tensor([[101, 2023, 2003, 1037, 3231, 102], [101, 3231, 102, 0, 0, 0]])
    feeds = (ids, (ids != 0).long(), torch.zeros_like(ids))
    fields = ['input_ids', 'attention_mask', 'token_type_ids']
    graph = args.output / 'onnx' / 'model.onnx'
    graph.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        Encoder(native).eval(), feeds, str(graph), input_names=fields, output_names=['last_hidden_state'],
        dynamic_axes={key: {0: 'batch', 1: 'sequence'} for key in [*fields, 'last_hidden_state']},
        opset_version=17, dynamo=False, external_data=False,
    )
    graph_record = {'path': 'onnx/model.onnx', 'size': graph.stat().st_size, 'sha256': hash_file(graph)}
    atomic_json(args.output / 'acquisition.json', {
        'version': 1, 'repository': receipt['repository'], 'revision': receipt['revision'],
        'files': [graph_record], 'state': 'EXPORTED_NOT_CERTIFIED',
        'exporter': {'recipe': args.kind + '.fp32.v1', 'script_sha256': hash_file(__file__),
                     'torch': torch.__version__, 'transformers': transformers.__version__},
    })
    print(json.dumps({'exported': True, 'graphs': 1, 'bytes': graph_record['size']}), flush=True)


if __name__ == '__main__':
    main()

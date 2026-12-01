"""Export the two native CLAP towers for deterministic single-clip fusion."""
import argparse
from pathlib import Path

from system_inference.appliance import clap
from system_inference.appliance.catalogue import atomic_json
from system_inference.appliance.onnx_export import export_with_weights
from system_inference.appliance.source_receipt import verify_receipt
from system_inference.registry import hash_file


def export(source, output):
    import numpy as np
    import torch
    from transformers import ClapFeatureExtractor, ClapModel

    class Audio(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.encoder = model.audio_model
            self.projection = model.audio_projection
            self.scale = model.logit_scale_a

        def forward(self, input_features):
            # Native fusion processing selects the only clip in a one-item batch.
            row = self.encoder(input_features=input_features, is_longer=torch.ones((1,1), dtype=torch.bool))
            projected = self.projection(row.pooler_output)
            return projected / projected.norm(dim=-1, keepdim=True) * self.scale.exp()

    class Text(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.encoder = model.text_model
            self.projection = model.text_projection

        def forward(self, input_ids, attention_mask):
            row = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            projected = self.projection(row.pooler_output)
            return projected / projected.norm(dim=-1, keepdim=True)

    torch.set_num_threads(2)
    model, info = ClapModel.from_pretrained(source, local_files_only=True, dtype=torch.float32,
                                            output_loading_info=True)
    if info['missing_keys'] or info['mismatched_keys']:
        raise ValueError('CLAP checkpoint is missing native parameters')
    model.eval()
    for tower in clap.NETWORKS:
        (output / 'onnx' / tower).mkdir(parents=True, exist_ok=True)
    extractor = ClapFeatureExtractor.from_pretrained(source, local_files_only=True)
    np.save(output/'onnx/mel.npy', extractor.mel_filters, allow_pickle=False)
    features = torch.zeros((1,4,1001,64), dtype=torch.float32)
    export_with_weights(Audio(model).eval(), (features,), ['input_features'], 'scaled_audio', output/'onnx/audio')
    ids = torch.ones((1,77), dtype=torch.long)
    ids[0,:5] = torch.tensor([0,17,34,21,2])
    export_with_weights(Text(model).eval(), (ids, ids.ne(1).long()), ['input_ids','attention_mask'],
                        'text_embedding', output/'onnx/text')


def main(argv=None):
    import torch
    import transformers

    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=[clap.KIND])
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    receipt = verify_receipt(args.source)
    clap.check_files({r['path']: r['sha256'] for r in receipt['files']})
    export(args.source, args.output)
    files = [{'path': name, 'size': (args.output/name).stat().st_size, 'sha256': hash_file(args.output/name)}
             for name in sorted(clap.EXPORT_FILES)]
    atomic_json(args.output/'acquisition.json', {
        'version': 1, 'repository': receipt['repository'], 'revision': receipt['revision'],
        'state': 'EXPORTED_NOT_CERTIFIED', 'files': files, 'exporter': {
            'recipe': clap.KIND + '.fp32.v1', 'script_sha256': hash_file(__file__),
            'torch': torch.__version__, 'transformers': transformers.__version__,
        },
    })


if __name__ == '__main__':
    main()

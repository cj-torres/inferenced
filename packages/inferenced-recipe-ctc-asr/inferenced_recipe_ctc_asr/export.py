"""Export the reviewed single-utterance, bidirectional wav2vec2 acoustic encoder."""
import argparse
from pathlib import Path

from system_inference.appliance import ctc_asr
from system_inference.appliance.catalogue import atomic_json
from system_inference.appliance.onnx_export import export_with_weights
from system_inference.appliance.source_receipt import verify_receipt
from system_inference.registry import hash_file


def export(model, folder):
    import torch

    class SingleUtterance(torch.nn.Module):
        def __init__(self, acoustic):
            super().__init__()
            self.frontend = acoustic.wav2vec2.feature_extractor
            self.projection = acoustic.wav2vec2.feature_projection
            self.encoder = acoustic.wav2vec2.encoder
            self.head = acoustic.lm_head

        def forward(self, input_values):
            features = self.frontend(input_values).transpose(1, 2)
            hidden, _ = self.projection(features)
            hidden = hidden + self.encoder.pos_conv_embed(hidden)
            # One unpadded utterance: every acoustic frame attends to every frame.
            for layer in self.encoder.layers:
                hidden = layer(hidden, attention_mask=None)[0]
            return self.head(self.encoder.layer_norm(hidden))

    if not model.config.do_stable_layer_norm or model.wav2vec2.adapter is not None:
        raise ValueError('Unexpected wav2vec2 encoder or adapter')
    torch.nn.utils.parametrize.remove_parametrizations(model.wav2vec2.encoder.pos_conv_embed.conv, 'weight')
    folder.mkdir(parents=True, exist_ok=True)
    export_with_weights(SingleUtterance(model).eval(), (torch.zeros(1, 8000),), ['input_values'], 'logits', folder,
                        dynamic_axes={'input_values': {1: 'samples'}, 'logits': {1: 'frames'}})


def main(argv=None):
    import torch
    import transformers
    from transformers import Wav2Vec2ForCTC

    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=ctc_asr.PROFILES)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    receipt = verify_receipt(args.source)
    ctc_asr.check_files(args.kind, {f['path']: f['sha256'] for f in receipt['files']})
    torch.set_num_threads(2)
    model, info = Wav2Vec2ForCTC.from_pretrained(args.source, local_files_only=True, weights_only=True,
        use_safetensors=False, dtype=torch.float32, attn_implementation='eager', output_loading_info=True)
    if info['missing_keys'] or info['unexpected_keys'] or info['mismatched_keys']:
        raise ValueError('Incomplete wav2vec2 acoustic model')
    with torch.inference_mode():
        export(model.eval(), args.output/'onnx')
    files = [{'path': name, 'size': (args.output/name).stat().st_size, 'sha256': hash_file(args.output/name)}
             for name in ('onnx/model.onnx','onnx/weights.bin')]
    atomic_json(args.output/'acquisition.json', {'version': 1, 'repository': receipt['repository'],
        'revision': receipt['revision'], 'state': 'EXPORTED_NOT_CERTIFIED', 'files': files,
        'exporter': {'recipe': args.kind + '.fp32.v1', 'script_sha256': hash_file(__file__),
                     'torch': torch.__version__, 'transformers': transformers.__version__}})


if __name__ == '__main__':
    main()

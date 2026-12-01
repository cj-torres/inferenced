"""Prepare the pinned published GPT-2 graph or an offline causal decoder export."""
import argparse
from pathlib import Path
import shutil

from system_inference.appliance.catalogue import atomic_json
from system_inference.appliance.causal_lm import PROFILES, T5, check_files
from system_inference.appliance.source_receipt import verify_receipt
from system_inference.registry import hash_file


def load_model(source, kind):
    import torch
    from transformers import AutoModelForCausalLM

    # OPT's published FP16 checkpoint predates safetensors. This exact hash is
    # verified before entering the restricted, tensor-only PyTorch unpickler.
    model, info = AutoModelForCausalLM.from_pretrained(
        source, dtype=torch.float32, local_files_only=True, trust_remote_code=False, weights_only=True,
        attn_implementation='eager', use_safetensors=kind != 'opt-125m-greedy', output_loading_info=True,
    )
    if info['missing_keys'] or info['mismatched_keys']:
        raise ValueError('Causal decoder checkpoint is incomplete')
    return model.eval()


def export_decoder(model, folder):
    import torch
    from system_inference.appliance.onnx_export import export_with_weights
    from system_inference.appliance.causal_lm import CONTEXT

    class Decoder(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids, position):
            # The graph serves one right-padded prompt. Future tokens have no
            # effect on the selected logit under causal attention.
            positions = torch.arange(CONTEXT, device=input_ids.device)[None, :]
            future = positions[:, None, :] > positions[:, :, None]
            additive = future[:, None].float() * torch.finfo(torch.float32).min
            hidden = self.model.model(input_ids=input_ids, attention_mask=additive, position_ids=positions,
                                      use_cache=False, return_dict=False)[0]
            return self.model.lm_head(torch.index_select(hidden, 1, position))[0, 0]

    ids = torch.full((1, CONTEXT), 7, dtype=torch.long)
    export_with_weights(Decoder(model).eval(), (ids, torch.tensor([3])), ['input_ids','position'], 'logits', folder)


def main(argv=None):
    import torch
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=PROFILES)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    receipt = verify_receipt(args.source)
    check_files(args.kind, {f['path']: f['sha256'] for f in receipt['files']})
    torch.set_num_threads(2)
    folder = args.output / 'onnx'
    folder.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.source, local_files_only=True, trust_remote_code=False)
    if args.kind == T5:
        # The pinned T5 tokenizer requests the Transformers punctuation and
        # contraction cleanup after all SentencePiece fragments have been joined.
        from tokenizers import decoders
        cleanup = [(' .','.'),(' ?','?'),(' !','!'),(' ,',','),(" ' ","'"),(" n't","n't"),
                   (" 'm","'m"),(" 's","'s"),(" 've","'ve"),(" 're","'re")]
        backend = tokenizer.backend_tokenizer
        backend.decoder = decoders.Sequence([backend.decoder, decoders.Fuse(),
                                             *(decoders.Replace(old,new) for old,new in cleanup)])
    tokenizer.backend_tokenizer.save(str(folder / 'tokenizer.json'))
    if args.kind == T5:
        for name in ('encoder_model.onnx','decoder_model.onnx'):
            shutil.copyfile(args.source/'onnx'/name, folder/name)
    elif args.kind == 'gpt2-greedy':
        shutil.copyfile(args.source / 'onnx/decoder_model.onnx', folder / 'model.onnx')
    else:
        export_decoder(load_model(args.source, args.kind), folder)
    records = [{'path': 'onnx/' + p.name, 'size': p.stat().st_size, 'sha256': hash_file(p)} for p in sorted(folder.iterdir())]
    atomic_json(args.output / 'acquisition.json', {
        'version': 1, 'repository': receipt['repository'], 'revision': receipt['revision'],
        'state': 'EXPORTED_NOT_CERTIFIED', 'files': records,
        'exporter': {'recipe': args.kind + '.fp32.v1', 'script_sha256': hash_file(__file__)},
    })


if __name__ == '__main__':
    main()

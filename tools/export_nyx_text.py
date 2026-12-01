"""Export the SigLIP text features used by Nyx Image 36M from a local pinned snapshot."""

import argparse
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnxruntime as ort
import torch
from transformers import SiglipTextModel


# google/siglip-base-patch16-224, revision 7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed
WEIGHTS_SHA256 = "2c63cb7d1f2e95ba501893cbb8faeb4ea9a3af295498d35097126228659c2af8"


class TextWindow(torch.nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, input_ids, attention_mask, token_indices):
        padding = (1 - attention_mask[:, None, None, :]).float() * torch.finfo(torch.float32).min
        features = self.encoder(input_ids=input_ids, attention_mask=padding)
        return features.pooler_output, features.last_hidden_state.index_select(1, token_indices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Pinned SigLIP snapshot with config.json and model.safetensors")
    parser.add_argument("--output", type=Path, required=True, help="New ONNX file for render_nyx.py")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    with TemporaryDirectory(dir=args.output.parent) as temp:
        verified = Path(temp) / "text.onnx"
        export_and_check(args.source, verified)
        os.link(verified, args.output)


def export_and_check(source_dir, output):
    with (source_dir / "model.safetensors").open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != WEIGHTS_SHA256:
            raise ValueError("The source weights differ from the pinned SigLIP checkpoint")
    torch.set_num_threads(2)
    encoder = SiglipTextModel.from_pretrained(source_dir, local_files_only=True, attn_implementation="eager").eval()
    wrapper = TextWindow(encoder).eval()
    ids = torch.arange(64).reshape(1, 64)
    mask = torch.ones_like(ids)
    indices = torch.arange(8, dtype=torch.int64)
    names = ["input_ids", "attention_mask", "token_indices"]
    with torch.inference_mode():
        torch.onnx.export(wrapper, (ids, mask, indices), str(output), opset_version=17,
                          input_names=names, output_names=["pool", "tokens"], dynamo=False, external_data=False)
        # Compare a second window to the native model's ordinary two-dimensional attention-mask path.
        mask[:, -9:] = 0
        indices = indices + 16
        native = encoder(input_ids=ids, attention_mask=mask)
        feeds = {key: value.numpy() for key, value in zip(names, (ids, mask, indices))}
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        session = ort.InferenceSession(str(output), options, providers=["CPUExecutionProvider"])
        pool, tokens = session.run(["pool", "tokens"], feeds)
        np.testing.assert_allclose(pool, native.pooler_output.numpy(), rtol=1e-3, atol=2e-4)
        np.testing.assert_allclose(tokens, native.last_hidden_state[:, indices].numpy(), rtol=1e-3, atol=2e-4)


if __name__ == "__main__":
    main()

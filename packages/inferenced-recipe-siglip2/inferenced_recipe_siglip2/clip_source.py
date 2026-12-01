"""Offline loader for the three reviewed, pinned CLIPModel checkpoints."""
from system_inference.appliance.visual_models import PROFILES, check
from system_inference.appliance.source_receipt import verify_receipt


def load(kind, source, *, export=False):
    import torch
    from transformers import CLIPModel

    receipt = verify_receipt(source)
    check(kind, {item['path']:item['sha256'] for item in receipt['files']})
    # The original OpenAI B/32 revision predates safetensors. Transformers
    # loads that single pinned state dictionary using PyTorch's weights-only unpickler.
    options = {'attn_implementation':'eager'} if export else {}
    network = CLIPModel.from_pretrained(str(source), local_files_only=True, trust_remote_code=False, weights_only=True,
                                        use_safetensors=PROFILES[kind]['weight'].endswith('.safetensors'),
                                        dtype=torch.float32, **options).eval()
    return receipt, network

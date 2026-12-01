# Image models on ONNX Runtime

The CPU vision environment adds Pillow for image decoding and resizing, and Tokenizers for text. ONNX Runtime executes the learned networks. Use `hf-infget install siglip2` for managed scoring. For the standalone Nyx example, install the CPU and vision extras from the checkout with `python -m pip install ./packages/inference-client '.[cpu,vision]'`.

| Model and task | What works in this release |
| --- | --- |
| SigLIP2 base, 224-pixel input | The daemon's `siglip2-pillow.v1` recipe scores candidate texts against an image. The CPU recipe was qualified against the pinned Google checkpoint with independently computed reference inputs and outputs. |
| Nyx Image 36M, text to sprite | The standalone example runs the text encoder and velocity network in ONNX Runtime and writes a 32×32 transparent PNG. It is a local example with two graphs. Its sampler has no daemon-level image-generation endpoint. |
| FLUX.2 Klein **base** 4B with PXART4, text or reference image to image | The VAE and representative adapter-fused denoiser blocks ran successfully on CPU. The complete generator still needs conversion, integration and end-to-end qualification. |

## Other models in the existing image service

Three existing image-conditioned recipes were exercised separately with a synthetic 64×48 reference and the registered network files. Their CPU workers used ONNX Runtime and ordinary image processing. Mosaic produced a 48×36 stylized image. U²-Net-P removed the background from 677 pixels in a 48×36 output. Nyx produced a reference-guided sprite with a six-step sampler. These checks cover the existing development recipes. The portable Nyx example below accepts text, and the candidate catalog lists the models it can install on a fresh daemon. [Mosaic-9 graph](https://huggingface.co/onnxmodelzoo/mosaic-9/tree/9a267ba8540fba8fb12bc78f3770e0fd9c923c56) · [U²-Net-P model loader and graph source](https://github.com/danielgatis/rembg/blob/main/rembg/sessions/u2netp.py) · [Release catalog](catalog.md)

The existing Limbic generator uses the distilled FLUX.2 Klein 4B checkpoint, a different pixel-art adapter and four sampling steps. It uses Diffusers in the development service. The base-model component checks below do not qualify this checkpoint or adapter. [Distilled Klein checkpoint](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294) · [Limbic adapter](https://huggingface.co/Limbicnation/pixel-art-lora/tree/0ac8e5c3400af68228811edc324721e25fc26777)

## Render a Nyx sprite

Use the Nyx velocity graph and the matching SigLIP tokenizer. The source checkpoint and the velocity graph can be downloaded once on another machine and copied to the target. Export the matching SigLIP text graph once if you do not already have it. The export script uses a separate PyTorch and Transformers environment. The rendering command only needs the CPU vision environment.

```sh
# In the export environment, using a local copy of the pinned SigLIP checkpoint
python tools/export_nyx_text.py --source /path/to/siglip-base-patch16-224 --output text.onnx

# In the CPU vision environment
python tools/render_nyx.py --text-encoder text.onnx --velocity nyx-image-36m.onnx \
  --tokenizer /path/to/siglip-base-patch16-224/tokenizer.json \
  --output compass.png --steps 30 --seed 42 'pixel art icon of a pocket compass'
```

[View the generated compass PNG](nyx-compass.png). This prompt completed a 30-step CPU render with NumPy sampling and both neural networks in ONNX Runtime. No PyTorch, Transformers, Diffusers, PEFT or Accelerate module was loaded in that process. [Nyx checkpoint and graph](https://huggingface.co/Bhoidy/nyx-image-36m/tree/3ac6af2a911f9d23525751a6bcc8689742690a0e) · [SigLIP checkpoint and tokenizer](https://huggingface.co/google/siglip-base-patch16-224/tree/7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed)

## Verify FLUX components

CPU ONNX Runtime reproduced the base checkpoint's VAE encoder and decoder at 64×64 and 64×80. The maximum relative root-mean-square error across these cases was below 0.0000025. We also compared the first single-stream and first dual-stream denoiser blocks at two sequence lengths against the original PyTorch blocks with the pixel-art adapter applied separately. For these fixed-strength fused blocks, the relative root-mean-square error stayed below 0.0000005.

Finishing the generator requires exporting the Qwen text encoder and the entire adapted denoiser, wiring up tokenization, guidance, scheduling and latent transforms, and comparing complete text-to-image and image-conditioned runs against the reference. Changing LoRA strength after export requires a separately fused artifact or an explicit adapter input in the graph. GPU memory and latency on a 3090 still need measurement for this version. The exact base checkpoint matters because the distilled Klein 4B uses a different sampling procedure. [FLUX.2 Klein base 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) · [PXART4 adapter](https://huggingface.co/adirik/pixel-art-lora-flux.2-klein-4B)

Reproduce a component check in an offline export environment with the pinned base and adapter files. The probe was tested with PyTorch 2.5.1, Diffusers 0.38, ONNX 1.19 and CPU ONNX Runtime. Each invocation writes one verified graph. Set the paths to local assets and choose a new output filename.

```sh
python tools/probe_flux_onnx.py --part dual-block --base /path/to/FLUX.2-klein-base-4B \
  --adapter /path/to/pixelart_lora.safetensors --output dual-block.onnx
```

Use `single-block`, `vae-encoder` or `vae-decoder` to check the other components. VAE checks take only the base and output paths.

# Draw a 768 × 768 image with Z-Image-Turbo

The standalone sampler takes a text prompt and writes a PNG. It runs the Qwen3 prompt encoder, the Z-Image denoiser and the VAE decoder sequentially on NVIDIA CUDA. The tested configuration uses nine Euler steps, a shift of three and a fixed 768 × 768 output. Set the seed to choose the starting noise.

From the repository root on Linux, use a CPU build environment for the downloader and a CUDA environment for the sampler. The commands require Python 3.12 or newer and a compatible NVIDIA driver. The bundle downloads about 10.7 GiB of pinned ONNX assets. Allow room for the download cache, staging files and the assembled bundle.

```bash
python3 -m venv .venv-z-build
.venv-z-build/bin/pip install ./packages/inference-client './packages/hf-infget[z-image-build]'
.venv-z-build/bin/hf-infget build-onnx Comfy-Org/Z-Image-Turbo \
  --python "$PWD/.venv-z-build/bin/python" --output "$PWD/z-image"

python3 -m venv .venv-z-cuda
.venv-z-cuda/bin/pip install ./packages/inference-client './packages/hf-infget[z-image]' \
  'nvidia-cuda-runtime==13.2.86' 'nvidia-cuda-nvrtc==13.2.86' 'nvidia-nvjitlink==13.2.86' \
  'nvidia-cublas==13.4.3.11' 'nvidia-cudnn-cu13==9.20.0.48' \
  'nvidia-cufft==12.2.0.57' 'nvidia-curand==10.4.2.66'
.venv-z-cuda/bin/python -m hf_infget.zimage_worker "$PWD/z-image" \
  --prompt 'A photograph of a red lighthouse on a rocky shore under a clear blue sky.' \
  --seed 947 --output lighthouse.png
```

Choose a new filename for each image. The sampler accepts plain text up to 512 formatted Qwen tokens. The build checks the token IDs, prompt embeddings, one denoising step and decoded pixels on CPU against a fixture derived directly from the original BF16 checkpoint.

The build pins the original Comfy-Org repository and the eight assets from the Smile Forge conversion. The independent reference loads the original BF16 denoiser, BF16 text encoder and FP32 VAE with Diffusers 0.38.0, Transformers 4.57.6 and PyTorch 2.5.1. This path runs as a standalone operator. [Source checkpoint](https://huggingface.co/Comfy-Org/Z-Image-Turbo/tree/6fc90a3b1b653e935a0d175e260736de25b84df5) · [ONNX conversion](https://huggingface.co/smile-forge/z-image-turbo-onnx/tree/afa4ac5b54baed391841402e7706b6cb01b555f7)

On an RTX 3090 with driver 595.99.02, two same-seed prompts produced a red lighthouse on a rocky shore and an orange cat with green eyes. Sampling both images took 65 seconds with fresh sessions for each stage and the graph files already verified. A separate run of the installed command, including verification of 10.7 GiB of graph assets, took 75 seconds for one image and reproduced the lighthouse PNG byte-for-byte. Measured denoising memory was 8,720 MiB on the GPU. The two images matched the original native checkpoints at 32.54 and 41.34 dB PSNR respectively. The CPU verification fixture had relative L2 errors of 1.51% for the prompt embedding, 2.22% for the denoised latent and 1.07% for decoded pixels.

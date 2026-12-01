# Run the MiniMax-H3 video codec on CPU

The standalone component encodes and reconstructs clips with the video VAE from the pinned Comfy-Org/MiniMax-H3 checkpoint. It accepts one 64 × 64 RGB image or a clip of exactly 22 such frames. The large decoder runs as 37 sequential ONNX sessions that share one weight file. Loading one session at a time keeps the whole decoder out of RAM. This component performs lossy reconstruction of supplied pixels. Prompt-to-video generation, text conditioning and audio require additional models. [Ranked checkpoint](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/4b53a35191437de05370da548e59aeabe2a5a09a/vae) · [Converted graphs](https://huggingface.co/lihaoyun6/MiniMax-H3-VAE-ONNX/tree/deacbbd48dd3bba13461fa29c2ea8ffb1042c5da)

## Build and run

Install `hf-infget` and give the builder a separate Python 3.12 environment. A fresh build downloads about 5.21 GB, stages a second copy, and writes a similarly sized output directory. Allow 17 GB of free disk.

```sh
/usr/bin/python3 -m venv vae-build
vae-build/bin/python -m pip install onnx==1.19.0 onnxruntime==1.29.0 numpy
hf-infget build-onnx Comfy-Org/MiniMax-H3 --python "$PWD/vae-build/bin/python" --output minimax-vae
python3 -m venv vae-run
vae-run/bin/python -m pip install onnxruntime==1.29.0 numpy
vae-run/bin/python minimax-vae/codec.py minimax-vae/sample-clip.npy reconstructed.npy
```

`codec.py` reads and writes NumPy arrays with dtype `uint8` and shape `[frames,64,64,3]`, with RGB channels last. The build includes a moving 22-frame sample. To round-trip one image using Pillow, convert the pixels to an array first.

```sh
vae-run/bin/python -m pip install Pillow
vae-run/bin/python -c 'from PIL import Image; import numpy as np; im=Image.open("photo.jpg").convert("RGB").resize((64,64)); np.save("input.npy",np.asarray(im)[None])'
vae-run/bin/python minimax-vae/codec.py input.npy output.npy
vae-run/bin/python -c 'from PIL import Image; import numpy as np; Image.fromarray(np.load("output.npy")[0]).save("reconstruction.png")'
```

The input signatures specialize the published graphs to a smaller spatial tile. The graph nodes, their order and their FP16 parameter values are retained. For 22 frames the runner encodes two 17-frame windows, pads the short window by repeating its last frame, and passes seven posterior means to the decoder. It removes three prepend frames from each of the decoder’s two output windows. For one frame it repeats the posterior seven times and returns the final reconstruction. The moving-circle qualification clip reached 20.92 dB peak signal-to-noise ratio (PSNR) over all 22 reconstructed frames. On a separate 22-frame pan across a coffee-cup photograph, the published runner reached 14.82 dB in 103 seconds using two CPU threads. A single-photo test reached 11.76 dB. The reconstruction retained the cup’s outline and lost fine detail at this resolution. [Upstream tiling implementation](https://github.com/lihaoyun6/ComfyUI-H3VAE_TRT/blob/main/minimax_trt_node.py)

## Checkpoint identity

The two ONNX graphs contain 559 parameter tensors. During release qualification, reversing the exporter’s matrix transposes and normalization vector reshapes produced the exact SHA-256 of the original 5,207,808,496-byte FP16 checkpoint, `7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522`. The original 70,528-byte prefix supplies the file header, two normalization vectors and one unused decoder mask token. The release ships the header metadata and hash commitments. It contains no bytes from those three tensors. Each offline build reconstructs and hashes every parameter byte after that prefix.

To reproduce the full-file identity check, obtain the first 70,528 bytes of the pinned checkpoint and point the verifier at the companion snapshot containing the three original ONNX files. This optional check requires the build environment and an installed `hf-infget` package.

```sh
curl -fsSL --range 0-70527 --max-filesize 70528 \
  https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/4b53a35191437de05370da548e59aeabe2a5a09a/vae/minimax_h3_video_vae_fp16.safetensors \
  -o original-prefix.bin
vae-build/bin/python -m pip install ./packages/inference-client ./packages/hf-infget
vae-build/bin/python -c 'import json,sys; from pathlib import Path; from importlib.resources import files; from hf_infget.minimax_vae_worker import audit; print(audit(Path(sys.argv[1]),json.loads(files("hf_infget").joinpath("minimax_vae_identity.json").read_text()),Path("original-prefix.bin").read_bytes()))' /path/to/converted/snapshot
```

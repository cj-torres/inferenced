# Read a document image with Unlimited-OCR on CPU

The standalone builder produces a document reader from Baidu’s pinned Unlimited-OCR checkpoint and the published SAM–CLIP visual encoder. Its six ONNX graphs handle image encoding, cached decoder attention, feed-forward projections, expert selection and combination, and output logits. The included runner reads one image at a time and selects the six routed experts for each token in the eleven sparse decoder layers. The original checkpoint supplies every numerical decoder weight. [Baidu checkpoint](https://huggingface.co/baidu/Unlimited-OCR/tree/17613a82366d5139300f00cf8984aef90dbfe57f) · [ONNX vision encoder](https://huggingface.co/naklitechie/Unlimited-OCR-DeepEncoder-ONNX/tree/2afd903a2d4f91f00ab4a05c9caf97038b2ddef2)

## Build

Install `hf-infget` and prepare a separate Linux Python 3.12 environment for the upstream native comparison. The downloaded snapshots use about 8.3 GB. Building makes a temporary copy of those assets and writes roughly 13 GB of output. Allow at least 32 GB of free disk for a fresh cache and build. A 32 GB RAM machine is a practical starting point for the FP32 reference.

```sh
/usr/bin/python3 -m venv ocr-build
ocr-build/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 torchvision==0.26.0
ocr-build/bin/python -m pip install transformers==4.57.6 tokenizers==0.22.2 \
  easydict==1.13 einops==0.8.2 Pillow==13.0.0 onnx==1.19.0 onnxruntime==1.29.0 numpy safetensors
hf-infget build-onnx baidu/Unlimited-OCR --python "$PWD/ocr-build/bin/python" --output unlimited-ocr
```

## Read an image

Copy the entire output directory to the serving machine. The memory-mapped `decoder.f32` and its `weights.json` index supply the graphs’ parameters. The runtime needs four Python packages.

```sh
python3 -m venv ocr-run
ocr-run/bin/python -m pip install onnxruntime==1.29.0 numpy Pillow tokenizers==0.22.2
ocr-run/bin/python unlimited-ocr/ocr.py invoice.png --max-tokens 64 --threads 4
```

The JSON output includes plain `text`, original `markup` with detector boxes, greedy `token_ids`, and `finish`. An `eos` finish indicates the model emitted its end token. A `length` finish indicates the requested budget ended first. The supported range is 1–128 generated tokens. The runner applies EXIF orientation, pads one RGB view to 1024 × 1024 and uses the model’s `<image>document parsing.` prompt. This recipe covers single images and bounded generation. Multi-page sessions, local crops and longer ring-cache generation remain outside its tested scope.

## Qualification

The build renders two different word images and computes their projections with Baidu’s native SAM, CLIP and projector in PyTorch FP32. It then runs Baidu’s original cached language model from the same pinned safetensors and requires the ONNX reader to reproduce every output token through EOS, including layout coordinates. On “SUN” and “MOON”, all 18 token IDs matched for each page. The predicted boxes differed by page and matched the native coordinates exactly. The largest absolute difference across either set of 327,680 image features was 0.000014. The `cases` in `build-receipt.json` record the per-page measurements and decoded outputs. This check covers the model conversion and two simple layouts. It provides no accuracy estimate for complex documents.

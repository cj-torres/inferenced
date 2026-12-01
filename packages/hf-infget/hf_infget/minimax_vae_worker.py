"""A bounded FP16 MiniMax-H3 video codec for 64×64 RGB frames on CPU."""
import argparse
from collections import defaultdict
import gc
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import zlib

CHECKPOINT = "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522"
DECODER_DATA = "minimax_h3_vae_decoder.onnx.data"


def original_name(tensor, node, header):
    if tensor.name in header:
        return tensor.name, False
    base = ".".join(node.name.strip("/").split("/")[:-1])
    if node.op_type == "MatMul":
        return base + ".weight", True
    # The exporter gives same-named normalizations under successive encoder
    # stages suffixes (_1 … _5) and broadcasts each affine channel vector.
    match = re.fullmatch(r"encoder.block\.(\d+)\.norm(\d+)(?:_(\d+))?", base)
    if match:
        block, norm, stage = match.groups()
        base = f"encoder.down.{stage or '0'}.block.{block}.norm{norm}"
    if ".norm" in base and node.op_type in {"Mul", "Add"}:
        return base + (".weight" if node.op_type == "Mul" else ".bias"), False
    raise ValueError("Unrecognized initializer " + tensor.name)


def audit(source, witness, original_prefix=None):
    """Reverse every exported tensor mapping and hash the ranked file in order."""
    import base64
    import numpy as np
    import onnx

    metadata = zlib.decompress(base64.b64decode(witness["header_zlib_base64"], validate=True))
    header = json.loads(metadata)
    known_prefix = 8 + len(metadata) + witness["native_only_bytes"]
    if witness["prefix_bytes"] != known_prefix or witness["source_sha256"] != CHECKPOINT:
        raise ValueError("Unexpected source witness")
    full = None
    if original_prefix is not None:
        if (len(original_prefix) != known_prefix or original_prefix[:8] != struct.pack("<Q", len(metadata))
                or hashlib.sha256(original_prefix).hexdigest() != witness["prefix_sha256"]
                or original_prefix[8:8 + len(metadata)] != metadata):
            raise ValueError("Original source prefix differs from its pinned digest")
        full = hashlib.sha256(original_prefix)
    digest = hashlib.sha256()
    entries = sorted((v["data_offsets"][0], k) for k, v in header.items() if k != "__metadata__")
    graphs = {}
    for kind in ("encoder", "decoder"):
        graph = onnx.load(source / f"minimax_h3_vae_{kind}.onnx", load_external_data=False).graph
        users = {input_name: node for node in graph.node for input_name in node.input}
        for t in graph.initializer:
            name, transpose = original_name(t, users[t.name], header)
            if name not in header or name in graphs:
                raise ValueError("Unexpected source tensor " + name)
            graphs[name] = (t, transpose)
    cursor = 0
    for start, name in entries:
        end = header[name]["data_offsets"][1]
        if start != cursor:
            raise ValueError("Invalid source offset " + name)
        cursor = end
        if name not in graphs:
            if end > witness["native_only_bytes"] or name not in {"latents_mean", "latents_std", "decoder.mask_token"}:
                raise ValueError("A source parameter is missing from the export")
            continue
        t, transpose = graphs[name]
        if t.data_type != onnx.TensorProto.FLOAT16:
            raise ValueError("Expected FP16 source parameter")
        if t.external_data:
            ref = {e.key: e.value for e in t.external_data}
            if ref["location"] != DECODER_DATA:
                raise ValueError("Unrecognized external parameter file")
            matrix = np.memmap(source / DECODER_DATA, dtype="<u2", mode="r",
                               offset=int(ref["offset"]), shape=tuple(t.dims))
        else:
            matrix = np.frombuffer(t.raw_data, dtype="<u2").reshape(t.dims)
        matrix = (matrix.T if transpose else matrix).reshape(header[name]["shape"])
        if matrix.nbytes != end - start:
            raise ValueError("Unexpected byte length for " + name)
        for block in np.array_split(matrix, max(1, matrix.nbytes // (8 << 20)), axis=0):
            data = np.ascontiguousarray(block)
            digest.update(data)
            if full is not None:
                full.update(data)
    if digest.hexdigest() != witness["suffix_sha256"] or cursor + 8 + len(metadata) != witness["source_bytes"]:
        raise ValueError("Exported tensors differ from the verified ranked checkpoint")
    if full is not None and full.hexdigest() != CHECKPOINT:
        raise ValueError("Whole-file reconstruction failed")
    return {"file": "vae/minimax_h3_video_vae_fp16.safetensors", "ranked_sha256": CHECKPOINT,
            "checkpoint_bytes": witness["source_bytes"], "tensors_from_graphs": len(graphs),
            "reconstructed_suffix_sha256": digest.hexdigest(), "source_only_bytes": witness["native_only_bytes"],
            "complete_file_rehashed_in_this_run": full is not None}


def shape(value, axes):
    dims = value.type.tensor_type.shape.dim
    del dims[:]
    for axis in axes:
        d = dims.add()
        if isinstance(axis, int):
            d.dim_value = axis
        else:
            d.dim_param = axis


def prepare(source, output):
    import onnx

    model = onnx.load(source / "minimax_h3_vae_encoder.onnx", load_external_data=False)
    shape(model.graph.input[0], (1, 3, "frames", 64, 64))
    shape(model.graph.output[0], (1, 48, "tokens", 4, 4))
    onnx.save_model(model, output / "encoder.onnx", save_as_external_data=True,
                    all_tensors_to_one_file=True, location="encoder.data", size_threshold=4096)
    del model
    decoder = onnx.load(source / "minimax_h3_vae_decoder.onnx", load_external_data=False)
    shape(decoder.graph.input[0], (1, 24, 7, 4, 4))
    shape(decoder.graph.output[0], (1, 3, 28, 64, 64))
    graph = onnx.shape_inference.infer_shapes(decoder).graph
    nodes = list(graph.node)
    users = defaultdict(set)
    for i, node in enumerate(nodes):
        for name in node.input:
            users[name].add(i)
    info = {v.name: v for v in (*graph.input, *graph.value_info, *graph.output)}
    params = {v.name: v for v in graph.initializer}
    cuts = [i + 1 for i, node in enumerate(nodes)
            if re.fullmatch(r"/decoder/transformer_blocks\.\d+/Add_1", node.name)]
    if len(cuts) != 36:
        raise ValueError("Expected 36 transformer residual blocks")
    ends = [0, *cuts, len(nodes)]
    for index, (begin, end) in enumerate(zip(ends, ends[1:])):
        part = nodes[begin:end]
        created = {name for node in part for name in node.output}
        needed = {name for node in part for name in node.input if name} - created
        live_out = [name for name in sorted(created)
                    if name == "pixel_tile" or any(consumer >= end for consumer in users[name])]
        stage = onnx.helper.make_graph(part, f"stage_{index}", [info[n] for n in sorted(needed - params.keys())],
                                       [info[n] for n in live_out], [params[n] for n in sorted(needed & params.keys())])
        onnx.save(onnx.helper.make_model(stage, opset_imports=decoder.opset_import, ir_version=decoder.ir_version),
                  output / f"decoder-{index:02}.onnx")
    shutil.copyfile(source / DECODER_DATA, output / DECODER_DATA)


def session(path, threads):
    import onnxruntime as ort

    settings = ort.SessionOptions()
    settings.intra_op_num_threads = threads
    settings.inter_op_num_threads = 1
    settings.enable_mem_pattern = False
    settings.enable_cpu_mem_arena = False
    settings.add_session_config_entry("session.disable_prepacking", "1")
    settings.log_severity_level = 3
    return ort.InferenceSession(str(path), settings, providers=["CPUExecutionProvider"])


def roundtrip(root, rgb, threads=2):
    """Accept uint8 [1|22,64,64,3]; return reconstructed uint8 frames and latent means."""
    import numpy as np

    if rgb.dtype != np.uint8 or rgb.shape not in {(1, 64, 64, 3), (22, 64, 64, 3)} or threads < 1:
        raise ValueError("Expected uint8 RGB frames [1 or 22,64,64,3] and positive threads")
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    normalized = ((rgb.astype(np.float32) / 255 - mean) / std).transpose(3, 0, 1, 2)[None].astype(np.float16)
    encoder = session(root / "encoder.onnx", threads)

    def moments(frames):
        return encoder.run(None, {"pixel_tile": frames})[0][:, :24]

    if len(rgb) == 1:
        latent = moments(normalized)
        tile = np.repeat(latent, 7, axis=2)
    else:
        # Upstream uses 17-frame causal chunks, repeats the last image to
        # finish a chunk, then drops the final three posterior tokens.
        tail = np.concatenate((normalized[:, :, 17:], np.repeat(normalized[:, :, -1:], 12, axis=2)), axis=2)
        latent = np.concatenate((moments(normalized[:, :, :17]), moments(tail)), axis=2)[:, :, :-3]
        tile = latent
    del encoder
    if tile.shape != (1, 24, 7, 4, 4) or not np.isfinite(tile).all():
        raise ValueError("Encoder returned invalid posterior means")
    # Encoder-to-decoder round trips use unstandardized posterior means: the
    # diffusion interface's latent standardization and its inverse cancel.
    live = {"latent_tile": tile}
    for index in range(37):
        decoder = session(root / f"decoder-{index:02}.onnx", threads)
        outputs = [v.name for v in decoder.get_outputs()]
        live.update(zip(outputs, decoder.run(outputs, {v.name: live[v.name] for v in decoder.get_inputs()})))
        del decoder
    decoded = live["pixel_tile"]
    if decoded.shape != (1, 3, 28, 64, 64) or not np.isfinite(decoded).all():
        raise ValueError("Decoder returned invalid pixels")
    # Split the two output windows at 20, remove three prepend frames from
    # each, and retain the 17+5 original positions.
    frames = decoded[:, :, -1:] if len(rgb) == 1 else np.concatenate((decoded[:, :, 3:20], decoded[:, :, 23:28]), axis=2)
    frames = frames[0].transpose(1, 2, 3, 0).astype(np.float32)
    reconstructed = np.rint(np.clip(frames * std + mean, 0, 1) * 255).astype(np.uint8)
    return reconstructed, latent


def fixture():
    import numpy as np

    yy, xx = np.mgrid[:64, :64]
    frames = []
    for step in range(22):
        frame = np.stack((45 + xx * 2, 60 + yy, 170 - xx), axis=-1).astype(np.uint8)
        frame[(xx - (16 + step)) ** 2 + (yy - 30) ** 2 < 12 ** 2] = (235, 175, 65)
        frames.append(frame)
    return np.stack(frames)


def build(source, output):
    from importlib.metadata import version
    import numpy as np

    converted = source / "converted"
    origin = audit(converted, json.loads(Path("/vae_identity.json").read_text()))
    gc.collect()
    prepare(converted, output)
    gc.collect()
    video = fixture()
    restored, latent = roundtrip(output, video)
    error = (restored.astype(np.float32) - video) / 255
    mse = float(np.mean(error ** 2))
    if not 0 < mse < 0.12 or np.array_equal(restored[0], restored[-1]):
        raise ValueError("Moving-clip reconstruction failed its quality checks")
    shutil.copyfile(__file__, output / "codec.py")
    np.save(output / "sample-clip.npy", video, allow_pickle=False)
    return {"scope": "64x64 video VAE only, 1 or 22 RGB frames, CPU FP16 graphs",
            "source_weight_identity": origin, "decoder_stages": 37, "fixture": "moving circle over RGB gradient",
            "frame_count": len(video), "frame_size": [64, 64], "posterior_shape": list(latent.shape),
            "reconstruction_psnr_db": float(-10 * np.log10(mse)),
            "pixel_output_sha256": hashlib.sha256(restored.tobytes()).hexdigest(),
            "software": {n: version(n) for n in ("onnx", "onnxruntime", "numpy")}}


if __name__ == "__main__":
    import numpy as np
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="NPY uint8 RGB array with 1 or 22 frames of 64x64")
    parser.add_argument("output", type=Path, help="write reconstructed frames as NPY")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    clip, _ = roundtrip(Path(__file__).resolve().parent, np.load(args.input, allow_pickle=False), args.threads)
    with args.output.open("wb") as stream:
        np.save(stream, clip, allow_pickle=False)

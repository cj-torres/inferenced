"""Speak one short plain-English phrase with the independently built OmniVoice graphs."""
import argparse
from pathlib import Path
import re
import wave


def synthesize(root, text, *, threads=2):
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    root = Path(root)
    text = re.sub(r"[ \t]+", " ", text.strip().replace("\n", "").replace("\r", ""))
    if not text or not text.isascii() or any(c in text for c in "<>[]"):
        raise ValueError("Supply a short plain-English phrase")
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    style = "<|lang_start|>en<|lang_end|><|instruct_start|>None<|instruct_end|>"
    prompt = tokenizer.encode(style).ids + tokenizer.encode("<|text_start|>" + text + "<|text_end|>", add_special_tokens=False).ids
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    model = ort.InferenceSession(str(root / "acoustic_lm/model.onnx"), options, providers=["CPUExecutionProvider"])
    length = model.get_inputs()[0].shape[-1]
    end = len(prompt) + 25
    if end > length:
        raise ValueError("Text exceeds the one-second recipe's token budget")
    ids = np.zeros((1,8,length),dtype=np.int64)
    ids[:,:,:len(prompt)] = prompt
    codes = ids[0,:,len(prompt):end]
    codes[:] = 1024
    audio_mask = np.zeros((1,length),dtype=np.bool_)
    audio_mask[:,len(prompt):end] = True
    attention = np.eye(length,dtype=np.bool_)[None,None,:,:]
    attention[:,:,:end,:end] = True
    feeds = {"input_ids":ids, "audio_mask":audio_mask, "attention_mask":attention,
             "position_ids":np.arange(length,dtype=np.int64)[None,:]}
    # Eight equal steps fill 8 x 25 codec positions. Conditioning, greedy
    # class choice and layer penalty match the selected native configuration.
    for _ in range(8):
        logits = model.run(["logits"], feeds)[0][0,:,len(prompt):end]
        peak = logits.max(-1,keepdims=True)
        log_probs = (logits-peak) - np.log(np.exp(logits-peak).sum(-1,keepdims=True))
        log_probs[...,1024] = -np.inf
        predicted = log_probs.argmax(-1)
        scores = log_probs.max(-1) - np.arange(8)[:,None]*5.
        scores[codes != 1024] = -np.inf
        chosen = np.unravel_index(np.argpartition(scores.ravel(), -25)[-25:], scores.shape)
        codes[chosen] = predicted[chosen]
    del model
    decoder = ort.InferenceSession(str(root / "codec_decoder/model.onnx"), options, providers=["CPUExecutionProvider"])
    audio, = decoder.run(None, {"audio_codes":np.ascontiguousarray(codes[None,:,:])})
    return codes.copy(), audio.ravel()


def main(argv=None):
    import numpy as np
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument("--text", required=True)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args(argv)
    _, audio = synthesize(args.bundle, args.text)
    if audio.shape != (24000,) or not np.isfinite(audio).all():
        raise ValueError("Unexpected codec waveform")
    with args.output.open("xb") as stream, wave.open(stream, "wb") as writer:
        writer.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        writer.writeframes(np.rint(np.clip(audio,-1,1)*32767).astype("<i2").tobytes())


if __name__ == "__main__":
    main()

"""Build the XTTS-v2 next-code decoder and 24 kHz vocoder for one shipped voice."""
import hashlib
import json
from pathlib import Path
from importlib.metadata import version

WEIGHTS = 'c7ea20001c6a0a841c77e252d8409f6a74fb423e79b3206a0771ba5989776187'
VOICE = 'Claribel Dervla'
LIMIT = 64


def load(source):
    import torch
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts
    from TTS.tts.layers.xtts.tokenizer import VoiceBpeTokenizer

    path = source/'model.pth'
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != WEIGHTS:
            raise ValueError('Unsupported XTTS source weights')
    # Metadata in the training checkpoint names four configuration classes. Load
    # those records as inert data, while retaining the restricted tensor loader.
    class Metadata:
        pass
    names = ['TTS.tts.configs.xtts_config.XttsConfig', 'TTS.tts.models.xtts.XttsArgs',
             'TTS.tts.models.xtts.XttsAudioConfig', 'TTS.config.shared_configs.BaseDatasetConfig']
    with torch.serialization.safe_globals([(Metadata, name) for name in names]):
        weights = torch.load(path, map_location='cpu', weights_only=True, mmap=True)['model']
    config = XttsConfig()
    config.load_json(str(source/'config.json'))
    model = Xtts(config)
    model.tokenizer = VoiceBpeTokenizer(vocab_file=str(source/'vocab.json'))
    model.init_models()
    training = {'torch_mel_spectrogram_style_encoder','torch_mel_spectrogram_dvae','dvae'}
    state = {k.removeprefix('xtts.'):v for k,v in weights.items() if k.removeprefix('xtts.').split('.')[0] not in training}
    model.load_state_dict(state, strict=True)
    model.gpt.init_gpt_for_inference(kv_cache=True)
    model.eval()
    voices = torch.load(source/'speakers_xtts.pth', map_location='cpu', mmap=True, weights_only=True)
    return model, voices[VOICE]


def modules(native, voice):
    import torch
    class NextCode(torch.nn.Module):
        def __init__(self):
            super().__init__()
            gpt = native.gpt
            self.gpt = gpt.gpt
            self.gpt.set_attn_implementation('eager')
            self.text, self.text_positions = gpt.text_embedding, gpt.text_pos_embedding
            self.mel, self.mel_positions = gpt.mel_embedding, gpt.mel_pos_embedding
            self.norm, self.head = gpt.final_norm, gpt.mel_head
            self.start, self.stop = gpt.start_text_token, gpt.stop_text_token
            self.register_buffer('conditioning', voice['gpt_cond_latent'].contiguous())

        def forward(self, text_ids, audio_ids):
            text = torch.cat((torch.full_like(text_ids[:,:1], self.start), text_ids,
                              torch.full_like(text_ids[:,:1], self.stop)), dim=1)
            text = self.text(text) + self.text_positions(text)
            audio = self.mel(audio_ids) + self.mel_positions(audio_ids)
            combined = torch.cat((self.conditioning, text, audio), dim=1)
            positions = torch.arange(combined.size(1), device=combined.device)
            mask = (positions[None,:] > positions[:,None]).float()[None,None] * torch.finfo(torch.float32).min
            hidden = self.gpt(inputs_embeds=combined, attention_mask=mask, use_cache=False, return_dict=False)[0]
            latent = self.norm(hidden[:, -1, :])
            return self.head(latent), latent

    class Vocoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = native.hifigan_decoder
            self.register_buffer('voice', voice['speaker_embedding'].contiguous())

        def forward(self, latents):
            return self.decoder(latents, self.voice).reshape(1, -1)
    return NextCode().eval(), Vocoder().eval()


def decoder_weights(model, path):
    """Write 1.5 GB of parameters incrementally, keeping them outside the protobuf."""
    import onnx
    from onnx import helper, TensorProto
    graph = onnx.load(path, load_external_data=False)
    params = model.state_dict()
    with path.with_suffix('.weights').open('wb') as out:
        for field in list(graph.graph.input):
            if field.name in ('text_ids','audio_ids'):
                continue
            value = params[field.name].detach().contiguous().numpy()
            offset = out.tell()
            out.write(memoryview(value).cast('B'))
            tensor = TensorProto(name=field.name, dims=value.shape, data_type=helper.np_dtype_to_tensor_dtype(value.dtype),
                                 data_location=TensorProto.EXTERNAL)
            for key, val in {'location':path.with_suffix('.weights').name,'offset':str(offset),'length':str(value.nbytes)}.items():
                tensor.external_data.add(key=key, value=val)
            graph.graph.initializer.append(tensor)
            graph.graph.input.remove(field)
    onnx.save_model(graph, path)


def sessions(directory):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    return [ort.InferenceSession(str(directory/name), options, providers=['CPUExecutionProvider'])
            for name in ('decoder.onnx', 'vocoder.onnx')]


def synthesize(decoder, vocoder, text_ids, budget):
    import numpy as np
    if (not 1 <= budget <= LIMIT or not isinstance(text_ids, list) or not 1 <= len(text_ids) <= 399
            or any(type(i) is not int or not 0 <= i < 6681 for i in text_ids)):
        raise ValueError('Use 1–399 XTTS text token IDs and a generation budget of 1–64 audio codes')
    source = np.asarray([text_ids], dtype=np.int64)
    codes, frames = [], []
    for _ in range(budget):
        prefix = np.asarray([[1024, *codes]], dtype=np.int64)
        logits, latent = decoder.run(None, {'text_ids':source, 'audio_ids':prefix})
        codes.append(int(logits.argmax()))
        frames.append(latent)
        if codes[-1] == 1025:
            break
    latents = np.stack(frames, axis=1)
    samples = vocoder.run(['waveform'], {'latents':latents})[0].ravel()
    if not np.isfinite(samples).all():
        raise ValueError('XTTS produced a nonfinite sample')
    return codes, latents, samples


def build(source, output):
    import numpy as np
    import torch

    torch.set_num_threads(3)
    native, voice = load(source)
    step, vocoder = modules(native, voice)
    text = torch.tensor([[33,71,89]], dtype=torch.long)
    seed = torch.tensor([[native.gpt.start_audio_token]], dtype=torch.long)
    next_path, voc_path = output/'decoder.onnx', output/'vocoder.onnx'
    torch.onnx.export(step, (text,seed), str(next_path), dynamo=False, export_params=False, do_constant_folding=False,
                      opset_version=17, input_names=['text_ids','audio_ids'], output_names=['next_logits','latent'],
                      dynamic_axes={'text_ids':{1:'source_tokens'}, 'audio_ids':{1:'audio_tokens'}})
    decoder_weights(step, next_path)
    torch.onnx.export(vocoder, (torch.ones(1,12,1024),), str(voc_path), dynamo=False, opset_version=17,
                      input_names=['latents'], output_names=['waveform'],
                      dynamic_axes={'latents':{1:'frames'},'waveform':{1:'samples'}})
    decoder, synth = sessions(output)
    cases = []
    for sentence, budget in [('Hello.', LIMIT), ('Good morning.', LIMIT), ('Yes.', 8)]:
        ids = torch.tensor([native.tokenizer.encode(sentence.lower(), lang='en')])
        kwargs = {'do_sample':False,'num_beams':1,'repetition_penalty':1.0,'max_new_tokens':budget,
                  'temperature':1.0,'top_p':1.0,'top_k':0}
        with torch.inference_mode():
            codes = native.gpt.generate(voice['gpt_cond_latent'],ids,**kwargs)[0].tolist()
            original = native.inference(sentence, 'en', voice['gpt_cond_latent'], voice['speaker_embedding'], **kwargs)
        observed, latents, samples = synthesize(decoder, synth, ids[0].tolist(), budget)
        if observed != codes:
            raise ValueError(f'XTTS greedy audio tokens differ for {sentence!r}: {observed} vs {codes}')
        reference = np.asarray(original['wav']).ravel()
        if samples.shape != reference.shape or not np.isfinite(samples).all():
            raise ValueError('XTTS ONNX waveform length differs from native synthesis')
        latent_error = float(np.abs(np.asarray(original['gpt_latents'])-latents).max())
        error = float(np.abs(reference-samples).max())
        cosine = float(np.dot(reference,samples)/(np.linalg.norm(reference)*np.linalg.norm(samples)))
        if latent_error > 0.01 or error > 0.01 or cosine < 0.999:
            raise ValueError(f'XTTS waveform disagrees with native synthesis ({latent_error}, {error}, {cosine})')
        finish = 'eos' if codes[-1] == native.gpt.stop_audio_token else 'length'
        cases.append({'text':sentence, 'text_ids':ids[0].tolist(), 'audio_codes':codes, 'finish':finish, 'budget':budget, 'samples':int(samples.size),
                      'max_latent_error':latent_error, 'max_waveform_error':error,'waveform_cosine':cosine})
    from shutil import copyfile
    copyfile(source/'vocab.json', output/'vocab.json')
    copyfile(source/'LICENSE.txt', output/'LICENSE.txt')
    copyfile(__file__, output/'synthesize.py')
    return {'reference':'Coqui XTTS-v2 native greedy GPT and HiFi-GAN', 'speaker':VOICE,'language':'en',
            'sample_rate_hz':24000, 'max_text_tokens':399,'max_new_audio_tokens':LIMIT,'audio_start_id':native.gpt.start_audio_token,
            'audio_stop_id':native.gpt.stop_audio_token,'repetition_penalty':1.0, 'fixtures':cases,
            'software':{name:version(name) for name in ('coqui-tts','transformers','torch','onnxruntime')},
            'procedure':'Use Coqui VoiceBpeTokenizer with vocab.json and language en (up to 399 source tokens). Start audio_ids with audio_start_id. Append each greedy next_logits ID until EOS or the specified budget (at most 64), collecting latent at every step including EOS. Pass the concatenated latents to vocoder.onnx.'}


def main():
    import argparse
    import wave
    import numpy as np
    parser = argparse.ArgumentParser(description='Synthesize 24 kHz speech with the built XTTS-v2 graphs')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--text', help='English text, using the original Coqui tokenizer in the build environment')
    source.add_argument('--text-ids', type=json.loads, help='Original English token IDs as a JSON list')
    parser.add_argument('--output', type=Path, required=True, help='New mono 24 kHz PCM WAV file')
    parser.add_argument('--max-codes', type=int, default=LIMIT)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    ids = args.text_ids
    if args.text is not None:
        from TTS.tts.layers.xtts.tokenizer import VoiceBpeTokenizer
        ids = VoiceBpeTokenizer(vocab_file=str(root/'vocab.json')).encode(args.text.strip().lower(), lang='en')
    codes, _, samples = synthesize(*sessions(root), ids, args.max_codes)
    with args.output.open('xb') as output, wave.open(output, 'wb') as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(24000)
        audio.writeframes(np.rint(np.clip(samples, -1, 32767/32768)*32768).astype('<i2').tobytes())
    print(json.dumps({'samples':int(samples.size), 'audio_codes':len(codes),
                      'finish':'eos' if codes[-1]==1025 else 'length'}))


if __name__ == '__main__':
    main()

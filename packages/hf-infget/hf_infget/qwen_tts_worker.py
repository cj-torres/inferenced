"""Offline greedy English synthesis and 24 kHz acoustic coding for ranked Qwen3-TTS Base."""
import argparse
import os
import json
from pathlib import Path
import wave

REPOSITORY = 'Qwen/Qwen3-TTS-12Hz-1.7B-Base'
REVISION = 'fd4b254389122332181a7c3db7f27e918eec64e3'
CONVERTED = 'onnx-community/Qwen3-TTS-12Hz-1.7B-Base'
CONVERTED_REVISION = '16ec6f3335d919e0e007d825a6f47fdd2cd77594'
GRAPHS = ('text_embed','codec_embed','residual_embed','talker','code_predictor','tok_encoder','tok_decoder','speaker_encoder')
FILES = ('config.json','tokenizer_config.json','vocab.json','merges.txt')


def tokenizer(root):
    from tokenizers import AddedToken, Regex, Tokenizer, models, normalizers, pre_tokenizers

    vocab, merges = models.BPE.read_file(str(root/'vocab.json'),str(root/'merges.txt'))
    tok = Tokenizer(models.BPE(vocab=vocab,merges=merges))
    tok.normalizer = normalizers.NFC()
    pattern = Regex(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(pattern,behavior='isolated'),
                                                pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=False)])
    entries = json.loads((root/'tokenizer_config.json').read_text())['added_tokens_decoder']
    for ident,entry in sorted(entries.items(),key=lambda p:int(p[0])):
        token = AddedToken(**entry)
        if entry['special']:
            tok.add_special_tokens([token])
        else:
            tok.add_tokens([token])
        if tok.token_to_id(entry['content']) != int(ident):
            raise ValueError('Qwen3-TTS tokenizer does not match the original vocabulary')
    return tok


def session(root, name, threads=4):
    import onnxruntime as ort
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = threads
    opt.inter_op_num_threads = 1
    opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    opt.enable_mem_pattern = False
    opt.enable_cpu_mem_arena = False
    opt.add_session_config_entry('session.disable_prepacking','1')
    return ort.InferenceSession(str(root/(name+'.onnx')),opt,providers=['CPUExecutionProvider'])


def prefix(root, graphs, text, threads, voice=None):
    import numpy as np

    if not isinstance(text,str) or not text.strip() or len(text)>2048 or '<|' in text:
        raise ValueError('Supply one short English phrase without control tokens')
    config = json.loads((root/'config.json').read_text())
    tc = config['talker_config']
    ids = tokenizer(root).encode('<|im_start|>assistant\n'+text+'<|im_end|>\n<|im_start|>assistant\n').ids
    if len(ids)>104:
        raise ValueError('The phrase accepts at most 96 text tokens')
    text_model = session(graphs,'text_embed',threads)
    def words(values):
        return text_model.run(None,{'text_ids':np.array([values],dtype=np.int64)})[0]
    bos,eos,pad = np.split(words([config['tts_bos_token_id'],config['tts_eos_token_id'],config['tts_pad_token_id']]),3,axis=1)
    role = words(ids[:3])
    body = words(ids[3:-5])
    del text_model
    codec_model = session(graphs,'codec_embed',threads)
    def codec(values):
        return codec_model.run(None,{'codec_ids':np.array([values],dtype=np.int64)})[0]
    codec_pad,codec_bos = tc['codec_pad_id'],tc['codec_bos_id']
    tags = codec([tc['codec_think_id'],tc['codec_think_bos_id'],tc['codec_language_id']['english'],tc['codec_think_eos_id'],
                  codec_pad,codec_bos])
    if voice is not None:
        speaker = session(graphs,'speaker_encoder',threads).run(None,{'audio':voice[None]})[0].reshape(1,1,-1)
        tags = np.concatenate((tags[:,:-2],speaker,tags[:,-2:]),axis=1)
    begin = np.concatenate((np.repeat(pad,tags.shape[1]-2,axis=1),bos),axis=1)+tags[:,:-1]
    body = np.concatenate((body,eos),axis=1)+codec([codec_pad]*(body.shape[1]+1))
    return ids,np.concatenate((role,begin,body,pad+codec([codec_bos])),axis=1),pad,tc


def acoustic_codes(root, graphs, text, max_frames=25, threads=4, voice=None):
    import numpy as np

    if not 1<=max_frames<=25 or not 1<=threads<=16:
        raise ValueError('Use 1–25 frames and 1–16 CPU threads')
    ids,hidden,trailing,tc = prefix(root,graphs,text,threads,voice)
    residual = session(graphs,'residual_embed',threads)
    predictor = session(graphs,'code_predictor',threads)
    talker = session(graphs,'talker',threads)
    result = []
    for i in range(max_frames):
        length = hidden.shape[1]
        logits,state = talker.run(None,{'inputs_embeds':hidden,
            'position_ids':np.broadcast_to(np.arange(length,dtype=np.int64),(3,1,length)).copy(),
            'attention_mask':np.ones((1,length),dtype=np.int64)})
        first = logits[0,-1].copy()
        eos = tc['codec_eos_token_id']
        stop_score = first[eos]
        first[-1024:] = -np.inf
        if i>=2:
            first[eos] = stop_score
        token = int(np.argmax(first))
        if token == eos:
            break
        frame = np.zeros((1,16),dtype=np.int64)
        frame[0,0] = token
        previous = state[:,-1,:].copy()
        for group in range(1,16):
            scores = predictor.run(None,{'talker_hidden':previous,'codec_ids':frame})[0]
            frame[0,group] = int(np.argmax(scores[0,group-1]))
        result.append(frame[0].copy())
        step = residual.run(None,{'codec_ids':frame})[0].reshape(1,1,-1)
        hidden = np.concatenate((hidden,step+trailing),axis=1)
    if not result:
        raise ValueError('Qwen3-TTS did not produce any acoustic frames')
    return ids,np.stack(result)


def decode(graphs, codes, threads=4):
    import numpy as np
    codes = np.asarray(codes)
    if codes.dtype!=np.int64 or codes.ndim!=2 or codes.shape[1]!=16 or not 1<=len(codes)<=25:
        raise ValueError('Expected 1–25 frames of 16 integer acoustic codes')
    if np.any(codes<0) or np.any(codes>=2048):
        raise ValueError('Qwen3-TTS acoustic IDs must be between 0 and 2047')
    padded = np.pad(codes,((0,25-len(codes)),(0,0)),mode='edge')[None]
    samples = session(graphs,'tok_decoder',threads).run(None,{'audio_codes':padded})[0][0,0,:len(codes)*1920]
    if not np.isfinite(samples).all():
        raise ValueError('Qwen3-TTS decoder returned nonfinite samples')
    return samples


def write_wav(path, samples):
    import numpy as np
    with Path(path).open('xb') as output, wave.open(output,'wb') as wav:
        wav.setparams((1,2,24000,0,'NONE',''))
        wav.writeframes(np.rint(np.clip(samples,-1,1)*32767).astype('<i2').tobytes())


def encoder_cases():
    import numpy as np
    t = np.arange(24000,dtype=np.float64)/24000
    yield np.zeros(24000,np.float32)
    for frequency in (260,300):
        yield (.2*np.sin(2*np.pi*frequency*t)+.08*np.sin(2*np.pi*390*t**2)).astype(np.float32)
    yield np.random.default_rng(777).normal(0,.06,24000).astype(np.float32)


def reference_signal():
    import numpy as np
    t = np.arange(72000,dtype=np.float64)/24000
    return (.2*np.sin(2*np.pi*(185*t+85*t*t))+.1*np.sin(2*np.pi*432*t)).astype(np.float32)


def qualify(root, graphs, baseline):
    import hashlib
    import numpy as np
    encoder = session(graphs,'tok_encoder')
    decoder = session(graphs,'tok_decoder')
    max_error = 0.
    for samples,case in zip(encoder_cases(),baseline['codec'],strict=True):
        values = encoder.run(None,{'audio':samples[None,None]})[0]
        if hashlib.sha256(values.astype('<i8').tobytes()).hexdigest() != case['code_sha256']:
            raise ValueError('Speech codec token IDs differ from the original native checkpoint')
        repeated = np.tile(values,(1,2,1))[:,:25,:].copy()
        decoded = decoder.run(None,{'audio_codes':repeated})[0][0,0]
        expected = np.asarray(case['probe_samples'])
        error = float(np.max(np.abs(decoded[::1297]-expected)))
        if not np.isfinite(decoded).all() or error > 1e-4:
            raise ValueError('Speech codec waveform differs from the original native checkpoint')
        max_error = max(max_error,error)
    del encoder,decoder
    voice = reference_signal()
    speaker = session(graphs,'speaker_encoder')
    embedding = speaker.run(None,{'audio':voice[None]})[0].reshape(-1)
    if not np.allclose(embedding[::31],baseline['speaker_probe'],atol=3e-4,rtol=0):
        raise ValueError('Speaker embedding differs from the original native checkpoint')
    del speaker
    matched = 0
    for case in baseline['synthesis']:
        ids,codes = acoustic_codes(root,graphs,case['text'],max_frames=len(case['codes']),
                                   voice=voice if case['conditioned'] else None)
        if ids != case['input_ids'] or codes.tolist() != case['codes']:
            raise ValueError('Synthesized acoustic frames differ from the original native talker')
        matched += codes.size
    return {'task':'short English speech synthesis','provider':'CPUExecutionProvider','reference':baseline['reference'],
            'codec_cases':len(baseline['codec']),'encoder_exact_code_ids':832,'codec_max_sampled_waveform_error':max_error,
            'synthesis_cases':len(baseline['synthesis']),'synthesis_exact_code_ids':matched,
            'output_sample_rate':24000,'max_frames':25,'max_seconds':2.0}


def build(source, output):
    import shutil
    # fetch_assets already checked each file's size and immutable source digest.
    graphs = output/'onnx'
    graphs.mkdir()
    for name in FILES:
        shutil.copyfile(source/name,output/name)
    for name in [*(group+'.onnx' for group in GRAPHS),'talker.onnx.data']:
        shutil.copyfile(source/'converted/cpu_fp32'/name,graphs/name)
    baseline = json.loads(Path(__file__).with_name('qwen_tts_baseline.json').read_text())
    return qualify(output,graphs,baseline)


def checked_bundle(directory):
    import hashlib
    directory = Path(directory).resolve(strict=True)
    receipt = json.loads((directory/'build-receipt.json').read_text())
    catalog = json.loads(Path(__file__).with_name('ranked_builds.json').read_text())
    if (receipt.get('repository'),receipt.get('revision'),receipt.get('method')) != (REPOSITORY,REVISION,'qwen3-tts'):
        raise ValueError('Expected a qualified build of the ranked Qwen3-TTS Base source')
    row = next(r for r in catalog['models'] if r['repository']==REPOSITORY and r['revision']==REVISION)
    plan = row['build']
    companion, = plan['companion_sources']
    if (companion['repository'],companion['revision']) != (CONVERTED,CONVERTED_REVISION):
        raise ValueError('Unknown Qwen3-TTS ONNX conversion')
    assets = [(n,size,sha) for n,size,sha in plan['files']]
    assets += [('onnx/'+Path(n).name,size,sha) for n,size,sha in companion['files']]
    for name,size,sha in assets:
        path = directory/name
        if not path.resolve(strict=True).is_relative_to(directory) or path.stat().st_size!=size:
            raise ValueError('Missing or unsafe Qwen3-TTS asset: '+name)
        digest = hashlib.sha256() if len(sha)==64 else hashlib.sha1(f'blob {size}\0'.encode())
        with path.open('rb') as stream:
            while chunk := stream.read(4*1024**2):
                digest.update(chunk)
        if digest.hexdigest()!=sha:
            raise ValueError('Qwen3-TTS asset differs from the pinned original or conversion: '+name)
    return directory


def read_voice(path):
    import numpy as np
    with wave.open(str(path),'rb') as wav:
        if (wav.getnchannels(),wav.getsampwidth(),wav.getframerate()) != (1,2,24000) or not 24000<=wav.getnframes()<=240000:
            raise ValueError('Supply a one-to-ten second, 24 kHz mono 16-bit PCM reference WAV')
        data = wav.readframes(wav.getnframes())
        if len(data)!=wav.getnframes()*2:
            raise ValueError('Truncated reference WAV')
    return np.frombuffer(data,dtype='<i2').astype(np.float32)/32768


def synthesize(bundle, output, *, text, reference, max_frames=25, threads=4):
    import tempfile,hashlib
    path = Path(output)
    if not path.parent.is_dir() or os.path.lexists(path):
        raise ValueError('Choose a new WAV filename in an existing directory')
    voice = read_voice(reference)
    root = checked_bundle(bundle)
    _,codes = acoustic_codes(root,root/'onnx',text,max_frames,threads,voice)
    samples = decode(root/'onnx',codes,threads)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        wav_path = Path(tmp)/'speech.wav'
        write_wav(wav_path,samples)
        os.link(wav_path,path)
    return {'repository':REPOSITORY,'revision':REVISION,'conversion_revision':CONVERTED_REVISION,
            'sample_rate':24000,'acoustic_frames':len(codes),'duration_seconds':len(samples)/24000,
            'reached_frame_limit':len(codes)==max_frames,'voice_conditioning':'reference',
            'output':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundle');p.add_argument('--output',required=True);p.add_argument('--text',required=True)
    p.add_argument('--reference',required=True,help='24 kHz mono 16-bit PCM speaker reference WAV, one to ten seconds')
    p.add_argument('--max-frames',type=int,default=25);p.add_argument('--threads',type=int,default=4)
    try:
        print(json.dumps(synthesize(**vars(p.parse_args(argv))),sort_keys=True))
    except (ValueError,OSError,ImportError,wave.Error) as error:
        p.exit(1,f'Qwen3-TTS synthesis failed: {error}\n')


if __name__ == '__main__':
    main()

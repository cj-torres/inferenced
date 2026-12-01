"""Offline CPU text-to-image sampling for the reviewed upstream SDXL ONNX bundle."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time

REPOSITORY = 'stabilityai/stable-diffusion-xl-base-1.0'
REVISION = '462165984030d82259a11f4367a4eed129e94a7b'
LATENT_SCALE = 0.13025  # vae/config.json at REVISION


def checked_bundle(directory):
    directory = Path(directory).resolve(strict=True)
    receipt = json.loads((directory/'build-receipt.json').read_text())
    if (receipt.get('repository'),receipt.get('revision'),receipt.get('method')) != (REPOSITORY,REVISION,'upstream-onnx'):
        raise ValueError('Expected an hf-infget build of the reviewed SDXL base 1.0 revision')
    ranked = json.loads(Path(__file__).with_name('ranked_builds.json').read_text())
    row = next(row for row in ranked['models'] if row['repository'] == REPOSITORY and row['revision'] == REVISION)
    for name,size,digest in row['build']['files']:
        if name.startswith('vae_encoder/'):
            continue  # The text-to-image path only uses the VAE decoder.
        path = directory/name
        if not path.resolve(strict=True).is_relative_to(directory) or path.stat().st_size != size:
            raise ValueError('SDXL asset is missing or outside the bundle: ' + name)
        check = hashlib.sha256() if len(digest) == 64 else hashlib.sha1(f'blob {size}\0'.encode())
        with path.open('rb') as handle:
            while chunk := handle.read(4*1024**2):
                check.update(chunk)
        if check.hexdigest() != digest:
            raise ValueError('SDXL asset failed its pinned digest: ' + name)
    return directory


def token_ids(directory, text):
    from tokenizers import AddedToken, Regex, Tokenizer, models, normalizers, pre_tokenizers
    import numpy as np

    # Each encoder uses CLIP BPE. The second vocabulary pads with "!".
    field = json.loads((directory/'tokenizer_config.json').read_text())
    start, end = '<|startoftext|>', '<|endoftext|>'
    vocab, merges = models.BPE.read_file(str(directory/'vocab.json'),str(directory/'merges.txt'))
    tokenizer = Tokenizer(models.BPE(vocab=vocab,merges=merges,end_of_word_suffix='</w>',unk_token=end))
    tokenizer.add_special_tokens([AddedToken(token,special=True,normalized=False)
                                  for token in dict.fromkeys((start,end,field['pad_token']))])
    tokenizer.normalizer = normalizers.Sequence([normalizers.NFC(),normalizers.Replace(Regex(r'\s+'),' '),normalizers.Lowercase()])
    pattern = Regex(r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+")
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(pattern,behavior='removed',invert=True),pre_tokenizers.ByteLevel(add_prefix_space=False)])
    tokens = tokenizer.encode(text.strip(),add_special_tokens=False).ids
    if len(tokens)>75:
        raise ValueError('An SDXL prompt exceeds the 75 content-token limit for this text encoder')
    values = [vocab[start],*tokens,vocab[end]]
    return np.array([values+[vocab[field['pad_token']]]*(77-len(values))],dtype=np.int64)


def euler_schedule(config, steps):
    import numpy as np

    required = {'_class_name':'EulerDiscreteScheduler','beta_schedule':'scaled_linear',
                'timestep_spacing':'leading','prediction_type':'epsilon','interpolation_type':'linear',
                'trained_betas':None,'use_karras_sigmas':False}
    if any(config.get(k)!=v for k,v in required.items()):
        raise ValueError('Unsupported Euler scheduler configuration')
    total = config['num_train_timesteps']
    timeline = (np.arange(steps,dtype=np.int64)*(total//steps))[::-1] + config['steps_offset']
    betas = np.linspace(math.sqrt(config['beta_start']),math.sqrt(config['beta_end']),total,dtype=np.float32)**2
    cumulative = np.cumprod((1-betas).astype(np.float64)).astype(np.float32)
    sigmas = np.sqrt((1-cumulative[timeline])/cumulative[timeline])
    return timeline, np.append(sigmas,np.float32(0))


def session(directory, name, threads):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.enable_mem_pattern = False
    options.enable_cpu_mem_arena = False
    # Do not duplicate the multi-gigabyte FP32 UNet in packed weight buffers.
    options.add_session_config_entry('session.disable_prepacking','1')
    return ort.InferenceSession(str(directory/name/'model.onnx'),options,providers=['CPUExecutionProvider'])


def conditioning(directory, prompt, negative_prompt, threads):
    import numpy as np

    hidden = []
    for name, dtype, layer in (('text_encoder',np.int32,11),('text_encoder_2',np.int64,31)):
        tokenizer_dir = directory/name.replace('text_encoder','tokenizer')
        prompts = [negative_prompt,prompt] if negative_prompt is not None else [prompt]
        ids = np.concatenate([token_ids(tokenizer_dir,text) for text in prompts]).astype(dtype)
        encoder = session(directory,name,threads)
        outputs = [f'hidden_states.{layer}']
        if name == 'text_encoder_2':
            outputs.append('text_embeds')
        values = encoder.run(outputs,{'input_ids':ids})
        del encoder
        hidden.append(values[0])
        if len(values)==2:
            pooled = values[1]
    sequence = np.concatenate(hidden,axis=-1)
    if negative_prompt is None:
        sequence = np.concatenate([np.zeros_like(sequence),sequence])
        pooled = np.concatenate([np.zeros_like(pooled),pooled])
    return sequence,pooled


def denoise(directory, embeddings, initial, timesteps, sigmas, width, height, guidance, threads):
    import numpy as np

    model = session(directory,'unet',threads)
    sequence,pooled = embeddings
    ids = np.asarray([[height,width,0,0,height,width]],dtype=np.float32)
    latent = initial*np.sqrt(1+sigmas[0]**2).astype(np.float32)
    for i,timestep in enumerate(timesteps):
        sigma = sigmas[i]
        scaled = latent/np.sqrt(1+sigma**2).astype(np.float32)
        feeds = {'sample':scaled,'timestep':np.array([timestep],dtype=np.int64),'time_ids':ids}
        def predict(index):
            inputs = {**feeds,'text_embeds':pooled[index:index+1], 'encoder_hidden_states':sequence[index:index+1]}
            return model.run(['out_sample'],inputs)[0]
        positive = predict(1)
        if guidance > 1:
            negative = predict(0)
            noise = negative + np.float32(guidance)*(positive-negative)
        else:
            noise = positive
        if noise.shape != latent.shape or not np.isfinite(noise).all():
            raise ValueError('SDXL denoiser returned invalid noise predictions')
        latent = latent + noise*(sigmas[i+1]-sigma)
    return latent


def sample(bundle, output, *, prompt, negative_prompt=None, seed=0, steps=25, width=1024, height=1024, guidance=5., threads=4):
    import numpy as np
    import onnxruntime as ort
    import tokenizers
    from PIL import Image, PngImagePlugin

    if not isinstance(prompt,str) or not prompt.strip() or len(prompt)>4096:
        raise ValueError('Supply a nonempty prompt of at most 4096 characters')
    if negative_prompt is not None and (not isinstance(negative_prompt,str) or len(negative_prompt)>4096):
        raise ValueError('The optional negative prompt must contain at most 4096 characters')
    if not 0<=seed<2**64 or not 2<=steps<=100 or not 1<=threads<=32 or not 1<=guidance<=30:
        raise ValueError('Use 2–100 steps, a 64-bit unsigned seed, 1–32 threads and guidance between 1 and 30')
    if any(not 256<=dimension<=1024 or dimension%64 for dimension in (height,width)):
        raise ValueError('Each image dimension must be a multiple of 64 between 256 and 1024')
    output = Path(output)
    if not output.parent.is_dir() or os.path.lexists(output):
        raise ValueError('Choose a new output filename in an existing directory')
    started = time.monotonic()
    directory = checked_bundle(bundle)
    timesteps,sigmas = euler_schedule(json.loads((directory/'scheduler/scheduler_config.json').read_text()),steps)
    embeddings = conditioning(directory,prompt,negative_prompt,threads)
    initial = np.random.Generator(np.random.PCG64(seed)).standard_normal((1,4,height//8,width//8),dtype=np.float32)
    latent = denoise(directory,embeddings,initial,timesteps,sigmas,width,height,guidance,threads)
    decoder = session(directory,'vae_decoder',threads)
    values = decoder.run(['sample'],{'latent_sample':latent/np.float32(LATENT_SCALE)})[0]
    if values.shape!=(1,3,height,width) or not np.isfinite(values).all():
        raise ValueError('SDXL VAE returned invalid image data')
    rgb = np.rint(np.clip(values[0].transpose(1,2,0)*.5+.5,0,1)*255).astype(np.uint8)
    info = {'repository':REPOSITORY,'revision':REVISION,'provider':'CPUExecutionProvider','prompt':prompt,
            'negative_prompt':negative_prompt,'width':width,'height':height,'seed':seed,'steps':steps,
            'guidance':guidance,'threads':threads,'scheduler':'EulerDiscreteScheduler',
            'rng':'NumPy PCG64','software':{'numpy':np.__version__,'onnxruntime':ort.__version__,
                                             'tokenizers':tokenizers.__version__,'pillow':Image.__version__}}
    meta = PngImagePlugin.PngInfo()
    meta.add_text('sdxl',json.dumps(info,sort_keys=True))
    with tempfile.NamedTemporaryFile(dir=output.parent,suffix='.png') as tmp:
        Image.fromarray(rgb).save(tmp,format='PNG',pnginfo=meta)
        tmp.flush()
        os.link(tmp.name, output)
    with output.open('rb') as handle:
        checksum = hashlib.file_digest(handle,'sha256').hexdigest()
    return {**info,'output':str(output),'sha256':checksum,'seconds':round(time.monotonic()-started,2)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundle',type=Path,help='Completed hf-infget build of SDXL base 1.0')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--prompt',required=True)
    p.add_argument('--negative-prompt')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--steps',type=int,default=25)
    p.add_argument('--width',type=int,default=1024)
    p.add_argument('--height',type=int,default=1024)
    p.add_argument('--guidance',type=float,default=5.)
    p.add_argument('--threads',type=int,default=4)
    args = p.parse_args(argv)
    try:
        print(json.dumps(sample(**vars(args)),sort_keys=True))
    except (OSError,ValueError,ImportError) as error:
        p.exit(1,f'SDXL sampling failed: {error}\n')


if __name__ == '__main__':
    main()

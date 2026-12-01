"""Lower the three reviewed WhisperKit Tiny English MIL programs to CPU ONNX."""
import json
import re
import struct
from pathlib import Path
import numpy as np

TENSOR = re.compile(r'tensor<(\w+), \[([\d, ]*)\]> (\w+)')
DTYPES = {'fp16':np.float32, 'int32':np.int32, 'bool':np.bool_}
def types(text):
    return [(name, ty, [int(n) for n in dims.split(', ') if n]) for ty,dims,name in TENSOR.findall(text)]

def read_value(raw, dtype, shape, blob):
    if raw.startswith('BLOBFILE'):
        if dtype!='fp16': raise ValueError('Unexpected weight type')
        offset = int(re.search(r'offset = tensor<uint64, \[\]>\((\d+)\)', raw)[1])
        magic, code, nbytes, start = struct.unpack_from('<IIQQ',blob,offset)
        if (magic,code)!=(0xdeadbeef,1) or nbytes!=2*np.prod(shape,dtype=int) or start+nbytes>len(blob):
            raise ValueError('Invalid FP16 weight range')
        return np.frombuffer(blob[start:start+nbytes],dtype='<f2').reshape(shape).astype('float32')
    if dtype=='fp16':
        if shape or not raw.lower().startswith(('0x','-0x')):
            raise ValueError('Unexpected inline FP16 constant '+raw[:90])
        return np.asarray(float.fromhex(raw),dtype='float32')
    value=json.loads(raw)
    if dtype=='string':return value
    return np.asarray(value,dtype=DTYPES[dtype]).reshape(shape)


def convert(mil, weights, output):
    import onnx
    from onnx import helper, numpy_helper
    import hashlib
    learned = set()
    text=mil.read_text()
    blob=weights.read_bytes()
    signature, = re.findall(r'func main<ios16>\((.*?)\) \{',text)
    returned, = re.findall(r'\} -> \(([^)]*)\);',text)
    inputs=types(signature);outputs=returned.split(', ')
    def info(name,ty,shape):
        return helper.make_tensor_value_info(name,helper.np_dtype_to_tensor_dtype(np.dtype(DTYPES[ty])),shape)
    dims={n:sh for n,_,sh in inputs}
    all_types={n:(ty,sh) for n,ty,sh in inputs}
    data={};nodes=[];weights_used=set()
    def literal(value):
        name='_onnx_const_'+str(len(data))
        data[name]=np.asarray(value)
        return name
    def emit(op,args,outs,**attrs):
        for a in args:
            if a in data: weights_used.add(a)
        nodes.append(helper.make_node(op,args,outs,**attrs))
    def temp(op,args,**attrs):
        var='_onnx_tmp_'+str(len(nodes));emit(op,args,[var],**attrs);return var
    for line in text.splitlines():
        if ' = ' not in line or not line.lstrip().startswith('tensor<'):continue
        lhs,rhs=line.strip().split(' = ',1);descs=types(lhs)
        results=[n for n,_,_ in descs]; y=results[0]
        for name,ty,sh in descs:
            dims[name]=sh;all_types[name]=(ty,sh)
        match=re.fullmatch(r'(\w+)\((.*?)\)\[name = .*\];',rhs)
        op,raw=match.groups()
        if op=='const':
            val=re.search(r', val = tensor<\w+, \[[\d, ]*\]>\((.*)\)\];$',rhs)[1]
            data[y]=read_value(val,descs[0][1],descs[0][2],blob)
            if val.startswith('BLOBFILE'):
                learned.add(hashlib.sha256(np.ascontiguousarray(data[y], dtype='<f2')).digest())
            continue
        a=dict(re.findall(r'(\w+) = (\([^()]*\)|\w+)',raw))
        def c(k):return data[a[k]].tolist() if isinstance(data[a[k]],np.ndarray) else data[a[k]]
        x=a.get('x')
        def node(op,ins,**attrs):emit(op,ins,results,**attrs)
        if op in ('mul','sub','add','maximum','identity','square'):
            name={'mul':'Mul','sub':'Sub','add':'Add','maximum':'Max','identity':'Identity','square':'Mul'}[op]
            node(name,[x,a['y']] if 'y' in a else ([x,x] if op=='square' else [x]))
        elif op=='conv':
            pad=c('pad');spatial=len(c('strides'))
            if c('pad_type') not in ('valid','custom'):raise ValueError('Unsupported Conv padding')
            node('Conv',[x,a['weight']]+([a['bias']] if 'bias' in a else []),strides=c('strides'),
                 dilations=c('dilations'),group=c('groups'),pads=(pad[::2]+pad[1::2]) if pad else [0]*(2*spatial))
        elif op=='gelu':
            if c('mode')!='EXACT':raise ValueError('Unsupported gelu '+c('mode'))
            node('Gelu',[x])
        elif op=='layer_norm':
            axes=literal(np.array(c('axes'),np.int64))
            mean=temp('ReduceMean',[x,axes],keepdims=1)
            delta=temp('Sub',[x,mean]);variance=temp('ReduceMean',[temp('Mul',[delta,delta]),axes],keepdims=1)
            node('Div',[delta,temp('Sqrt',[temp('Add',[variance,a['epsilon']])])])
        elif op=='batch_norm':
            node('BatchNormalization',[x,a['gamma'],a['beta'],a['mean'],a['variance']],epsilon=float(c('epsilon')))
        elif op=='slice_by_index':
            ends=np.where(c('end_mask'),np.iinfo(np.int64).max,c('end')).astype(np.int64)
            start=np.array(c('begin'),np.int64)
            squeeze=np.flatnonzero(c('squeeze_mask')).tolist() if 'squeeze_mask' in a else []
            for axis in squeeze:ends[axis]=start[axis]+1
            args=[x,literal(start),literal(ends)]
            if squeeze:node('Squeeze',[temp('Slice',args),literal(np.asarray(squeeze,np.int64))])
            else:node('Slice',args)
        elif op in ('reshape','squeeze','expand_dims'):
            key='shape' if op=='reshape' else 'axes'; v=np.array(c(key),np.int64)
            node({'reshape':'Reshape','squeeze':'Squeeze','expand_dims':'Unsqueeze'}[op],[x,literal(v)])
        elif op=='transpose':node('Transpose',[x],perm=c('perm'))
        elif op in ('einsum','concat'):
            values=a['values'][1:-1].split(', ')
            if op=='einsum':node('Einsum',values,equation=c('equation'))
            elif not c('interleave'):node('Concat',values,axis=c('axis'))
            else:raise ValueError('Unsupported interleaving')
        elif op=='softmax':node('Softmax',[x],axis=c('axis'))
        elif op=='pad':
            flat=c('pad');rank=len(dims[x]);pair=[0]*(rank*2-len(flat))+flat
            node('Pad',[x,literal(np.array(pair[::2]+pair[1::2],np.int64)),a['constant_val']],mode=c('mode'))
        elif op=='matmul':
            args=[]
            for side in ['x','y']:
                z=a[side]
                if c('transpose_'+side):
                    perm=list(range(len(dims[z])));perm[-2:]=perm[:-3:-1];z=temp('Transpose',[z],perm=perm)
                args.append(z)
            node('MatMul',args)
        elif op=='log':
            node('Log',[temp('Add',[x,a['epsilon']])] if c('epsilon') else [x])
        elif op in ('reduce_mean','reduce_max'):
            node({'reduce_mean':'ReduceMean','reduce_max':'ReduceMax'}[op],[x]+([literal(np.array(c('axes'),np.int64))] if 'axes' in a else []),keepdims=int(c('keep_dims')))
        elif op=='gather':
            if c('batch_dims')!=0:raise ValueError('Unsupported batch gather')
            node('Gather',[x,a['indices']],axis=c('axis'))
        elif op=='split':node('Split',[x,literal(np.array(c('split_sizes'),np.int64))],axis=c('axis'))
        elif op=='linear':
            node('Add',[temp('MatMul',[x,temp('Transpose',[a['weight']],perm=[1,0])]),a['bias']])
        else:raise ValueError('Unrecognized MIL operation '+op)
    inits=[numpy_helper.from_array(data[n],n) for n in sorted(weights_used)]
    graph=helper.make_graph(nodes,mil.parent.name,[info(*i) for i in inputs],[info(n,*all_types[n]) for n in outputs],inits)
    model=helper.make_model(graph,opset_imports=[helper.make_opsetid('',20)],ir_version=10)
    onnx.checker.check_model(model)
    onnx.save(model,output)
    return learned


PROGRAMS = ('MelSpectrogram','AudioEncoder','TextDecoder')
BUDGET = 64


def open_sessions(directory):
    import onnxruntime as ort
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 2
    settings.inter_op_num_threads = 1
    return [ort.InferenceSession(str(directory/(name+'.onnx')), settings, providers=['CPUExecutionProvider'])
            for name in PROGRAMS]


def read_window(path):
    import wave
    with wave.open(str(path), 'rb') as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth(), audio.getcomptype()) != (16000,1,2,'NONE'):
            raise ValueError('Supply mono 16 kHz signed 16-bit PCM WAV audio')
        if not 1 <= audio.getnframes() <= 480000:
            raise ValueError('Supply one nonempty audio window of up to 30 seconds')
        samples = np.frombuffer(audio.readframes(audio.getnframes()),dtype='<i2').astype('float32')/32768
        if len(samples) != audio.getnframes():
            raise ValueError('Incomplete WAV payload')
    return np.pad(samples,(0,480000-len(samples)))


def timestamp_mask(logits, sequence, config):
    eos = config['eos_token_id']
    begin = config['no_timestamps_token_id']+1
    logits[begin-1] = -np.inf
    last = bool(sequence) and sequence[-1] >= begin
    previous = len(sequence)<2 or sequence[-2] >= begin
    if last:
        if previous:
            logits[begin:] = -np.inf
        else:
            logits[:eos] = -np.inf
    stamps = [token for token in sequence if token>=begin]
    if stamps:
        limit = stamps[-1] if last and not previous else stamps[-1]+1
        logits[begin:limit] = -np.inf
    if not sequence:
        logits[:begin] = -np.inf
        logits[begin+config['max_initial_timestamp_index']+1:] = -np.inf
    if np.logaddexp.reduce(logits[begin:]) > np.max(logits[:begin]):
        logits[:begin] = -np.inf


def decode(sessions, config, tokenizer, audio, budget, timestamps=False):
    if not 1 <= budget <= BUDGET:
        raise ValueError('Use a token budget from 1 to 64')
    mel, = sessions[0].run(None, {'audio':audio})
    encoded, = sessions[1].run(None, {'melspectrogram_features':mel})
    if not np.isfinite(mel).all() or not np.isfinite(encoded).all():
        raise ValueError('WhisperKit produced nonfinite audio features')
    cache = [np.zeros((1,1536,1,448),np.float32) for _ in range(2)]
    mask = np.zeros((1,448),np.float32)
    padding = np.full((1,448),-10000,np.float32)
    prefix = [config['decoder_start_token_id']]
    if not timestamps:
        prefix.append(config['no_timestamps_token_id'])
    token = prefix[0]
    generated = []
    finish = 'length'
    for position in range(len(prefix)+budget-1):
        mask.fill(0)
        mask[0,position] = 1
        padding[0,position] = 0
        args = {'cache_length':np.array([position],np.int32), 'decoder_key_padding_mask':padding,
                'encoder_output_embeds':encoded, 'input_ids':np.array([token],np.int32),
                'key_cache':cache[0], 'kv_cache_update_mask':mask, 'value_cache':cache[1]}
        logits, keys, values = sessions[2].run(['logits','key_cache_updates','value_cache_updates'], args)
        cache[0][:,:,:,position:position+1] = keys
        cache[1][:,:,:,position:position+1] = values
        if position+1 < len(prefix):
            token = prefix[position+1]
            continue
        scores = logits.ravel().astype(np.float64)
        if not np.isfinite(scores).all():
            raise ValueError('WhisperKit produced nonfinite token scores')
        scores[config['suppress_tokens']] = -np.inf
        if not generated:
            scores[config['begin_suppress_tokens']] = -np.inf
        if timestamps:
            timestamp_mask(scores, generated, config)
        token = int(np.argmax(scores))
        if token == config['eos_token_id']:
            finish = 'eos'
            break
        generated.append(token)
    time_begin = config['no_timestamps_token_id']+1
    text = tokenizer.decode([i for i in generated if i<time_begin],skip_special_tokens=True).strip()
    result = {'text':text, 'tokens':generated,'finish':finish}
    if timestamps:
        result['timestamp_seconds'] = [round((i-time_begin)*0.02,2) for i in generated if i>=time_begin]
    return result, mel, encoded


def build(source, output):
    import hashlib
    from importlib.metadata import version
    from importlib.resources import files
    from shutil import copyfile
    import torch
    from tokenizers import Tokenizer
    from safetensors import safe_open
    from transformers import AutoTokenizer, WhisperFeatureExtractor, WhisperForConditionalGeneration

    archive = source/'openai_whisper-tiny.en'
    original = source/'native-reference'
    coverage = {}
    for tag in PROGRAMS:
        folder = archive/(tag+'.mlmodelc')
        learned = convert(folder/'model.mil', folder/'weights/weight.bin', output/(tag+'.onnx'))
        if tag == 'MelSpectrogram':
            continue
        prefix = 'model.encoder.' if tag == 'AudioEncoder' else 'model.decoder.'
        count = parameters = 0
        with safe_open(original/'model.safetensors', framework='numpy') as weights:
            for key in weights.keys():
                if not key.startswith(prefix):
                    continue
                value = weights.get_tensor(key)
                if not any(hashlib.sha256(np.ascontiguousarray(array,dtype='<f2')).digest() in learned
                           for array in (value,value.T)):
                    raise ValueError(f'{tag} lacks the original FP16 tensor {key}')
                count += 1
                parameters += value.size
        if not count:
            raise ValueError('Empty native parameter set')
        coverage[tag] = {'tensors':count,'parameters':parameters}
    for name, directory in [('generation_config.json',archive),('tokenizer.json',original)]:
        copyfile(directory/name, output/name)
    copyfile(__file__, output/'transcribe.py')
    config = json.loads((archive/'generation_config.json').read_text())
    tok = Tokenizer.from_file(str(output/'tokenizer.json'))
    sessions = open_sessions(output)
    torch.set_num_threads(2)
    model = WhisperForConditionalGeneration.from_pretrained(original,local_files_only=True,dtype=torch.float32).eval()
    features = WhisperFeatureExtractor.from_pretrained(original,local_files_only=True)
    native_tokenizer = AutoTokenizer.from_pretrained(original,local_files_only=True)
    fixtures = files('inferenced_recipe_whisper').joinpath('fixtures')
    cases = []
    for filename, timestamps in [('speech-0.wav',False),('speech-1.wav',False),('speech-0.wav',True),
                                 ('speech-es.wav',False),('silence.wav',False)]:
        audio = read_window(fixtures/filename)
        result, mil_mel, mil_encoded = decode(sessions,config,tok,audio,BUDGET,timestamps)
        native = features(audio,sampling_rate=16000,return_tensors='pt',return_attention_mask=True)
        with torch.inference_mode():
            encoded = model.model.encoder(native.input_features).last_hidden_state.numpy()
            ids = model.generate(**native,do_sample=False,max_new_tokens=BUDGET,return_timestamps=timestamps)[0].tolist()
        baseline = native_tokenizer.decode(ids,skip_special_tokens=True).strip()
        if result['tokens'] != ids or result['text'] != baseline:
            raise ValueError(f'WhisperKit and original English-tiny tokens differ for {filename}: {result} vs {ids}')
        cases.append({'audio':filename, 'timestamps':timestamps, **result,
                      'max_mel_difference':float(np.abs(mil_mel[:,:,0]-native.input_features.numpy()).max()),
                      'max_encoder_difference':float(np.abs(mil_encoded[:,:,0,:].transpose(0,2,1)-encoded).max())})
    return {'variant':'openai_whisper-tiny.en','scope':'single English 30-second window, greedy transcription',
            'original_checkpoint':'openai/whisper-tiny.en@87c7102498dcde7456f24cfd30239ca606ed9063',
            'reference':'Transformers CPU WhisperForConditionalGeneration.generate on the original checkpoint',
            'conversion':'WhisperKit MIL programs with original FP16 tensors and FP32 CPU arithmetic',
            'source_tensor_matches':coverage,'fixtures':cases,
            'software':{n:version(n) for n in ('onnx','onnxruntime','torch','transformers')}}


def main():
    import argparse
    from tokenizers import Tokenizer
    parser = argparse.ArgumentParser(description='Transcribe one English WAV window with the WhisperKit Tiny ONNX graphs')
    parser.add_argument('audio',type=Path)
    parser.add_argument('--timestamps',action='store_true')
    parser.add_argument('--max-tokens',type=int,default=BUDGET)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    config = json.loads((root/'generation_config.json').read_text())
    token = Tokenizer.from_file(str(root/'tokenizer.json'))
    result, _, _ = decode(open_sessions(root),config,token,read_window(args.audio),args.max_tokens,args.timestamps)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()

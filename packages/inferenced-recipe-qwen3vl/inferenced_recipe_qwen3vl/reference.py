"""Independent original-checkpoint Qwen multimodal fixtures, outside serving."""
from pathlib import Path
import argparse,json,subprocess
import numpy as np
from system_inference.registry import hash_file
from system_inference.appliance.catalogue import atomic_json


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--fixtures',required=True);p.add_argument('--output',required=True);p.add_argument('--task',choices=['embedding','generation'],required=True);args=p.parse_args(argv)
    import torch,transformers
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
    from transformers.video_utils import VideoMetadata
    from PIL import Image,ImageOps
    torch.set_num_threads(4)
    source=Path(args.source);fixtures=Path(args.fixtures);destination=Path(args.output);arrays=destination.with_suffix('.arrays');arrays.mkdir(parents=True,exist_ok=True)
    processor=AutoProcessor.from_pretrained(source,local_files_only=True,trust_remote_code=False)
    model=Qwen3VLForConditionalGeneration.from_pretrained(source,local_files_only=True,trust_remote_code=False,dtype=torch.float32,attn_implementation='eager').eval()
    results=[]
    cases=json.loads((fixtures/'qwen-cases.json').read_text())[args.task]
    def square(image):return ImageOps.pad(image.convert('RGB'),(256,256),method=Image.Resampling.BICUBIC,color=(255,255,255),centering=(.5,.5))
    for index,case in enumerate(cases):
        images=[];videos=[];metadata=[];messages=[]
        if args.task=='embedding':messages.append({'role':'system','content':[{'type':'text','text':"Represent the user's input."}]})
        content=[]
        for part in case['parts']:
            kind=part['type'];content.append({'type':kind,**({'text':part['text']} if kind=='text' else {})})
            if kind=='image':images.append(square(Image.open(fixtures/part['file'])))
            if kind=='video':
                path=fixtures/part['file']
                info=json.loads(subprocess.check_output(['/usr/bin/ffprobe','-v','error','-show_streams','-show_format','-of','json',str(path)]))
                stream=next(s for s in info['streams'] if s['codec_type']=='video');w,h=stream['width'],stream['height'];duration=float(info['format']['duration'])
                times=np.linspace(0,duration,4,endpoint=False)+duration/8;frames=[]
                for t in times:
                    raw=subprocess.check_output(['/usr/bin/ffmpeg','-v','error','-threads','1','-ss',str(float(t)),'-i',str(path),'-frames:v','1','-an','-pix_fmt','rgb24','-f','rawvideo','pipe:1'])
                    frames.append(np.asarray(square(Image.frombytes('RGB',(w,h),raw))))
                videos.append(np.stack(frames));metadata.append(VideoMetadata(total_num_frames=4,fps=1.,frames_indices=times.tolist()))
        messages.append({'role':'user','content':content})
        options={'text':[processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)],'return_tensors':'pt','return_mm_token_type_ids':True,'padding':False,'truncation':False}
        if images:options.update(images=images,images_kwargs={'do_resize':False})
        if videos:options.update(videos=videos,videos_kwargs={'do_resize':False,'do_sample_frames':False,'video_metadata':metadata})
        with torch.inference_mode():
            inputs=processor(**options)
            positions,delta=model.model.get_rope_index(inputs['input_ids'],inputs['mm_token_type_ids'],image_grid_thw=inputs.get('image_grid_thw'),video_grid_thw=inputs.get('video_grid_thw'),attention_mask=inputs.get('attention_mask'))
            if args.task=='embedding':
                output=model.model(**inputs,use_cache=False).last_hidden_state[:,-1,:].float()
                expected={'embedding':torch.nn.functional.normalize(output,dim=-1).numpy()}
            else:
                generated=model.generate(**inputs,do_sample=False,max_new_tokens=16,return_dict_in_generate=True,output_logits=True)
                tokens=generated.sequences[:,inputs['input_ids'].shape[1]:]
                top=[torch.topk(logits.float(),32,dim=-1) for logits in generated.logits]
                expected={'tokens':tokens.numpy(),'first_logits':generated.logits[0].float().numpy(),'top_indices':np.stack([v.indices.numpy()[0] for v in top]),'top_values':np.stack([v.values.numpy()[0] for v in top])}
        data={**{k:v.numpy() for k,v in inputs.items() if isinstance(v,torch.Tensor)},'position_ids':positions.numpy(),'rope_delta':delta.numpy(),**expected}
        path=arrays/(str(index)+'.npz');np.savez(path,**data)
        results.append({**case,'arrays':str(path.resolve()),'arrays_sha256':hash_file(path)})
        print(json.dumps({'reference_case':index,'task':args.task}),flush=True)
    atomic_json(destination,{'kind':'qwen3vl','task':args.task,'cases':results,'reference':{'torch':torch.__version__,'transformers':transformers.__version__,'source':str(source)}})


if __name__=='__main__':main()

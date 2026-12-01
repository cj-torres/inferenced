"""Qwen3-VL natural-input adapter; all learned computation uses ONNX."""
import json
from types import SimpleNamespace
import numpy as np
from PIL import Image,ImageOps
from system_inference.protocol import Fault
from system_inference.appliance import media
from system_inference.appliance.pipelines import Pipeline,normalized


class QwenVL(Pipeline):
    def load_processor(self):
        from transformers import AutoProcessor,AutoConfig
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel
        self.processor=AutoProcessor.from_pretrained(self.root,local_files_only=True,trust_remote_code=False)
        self.config=AutoConfig.from_pretrained(self.root,local_files_only=True,trust_remote_code=False)
        # These upstream routines construct positions from typed token/grid
        # metadata. No Transformers network is instantiated in this process.
        self.positioner=SimpleNamespace(config=self.config)
        self.positioner.get_vision_position_ids=Qwen3VLModel.get_vision_position_ids.__get__(self.positioner)
        self.positions=Qwen3VLModel.get_rope_index.__get__(self.positioner)
        generation=json.loads((self.root/'generation_config.json').read_text()) if (self.root/'generation_config.json').exists() else {}
        eos=generation.get('eos_token_id',self.processor.tokenizer.eos_token_id)
        self.eos={eos} if isinstance(eos,int) else set(eos)

    def square(self,image):
        return ImageOps.pad(image,(256,256),method=Image.Resampling.BICUBIC,color=(255,255,255),centering=(.5,.5))

    def prepare_messages(self,messages,paths):
        import torch
        from transformers.video_utils import VideoMetadata
        images=[];videos=[];metadata=[];clean=[]
        for message in messages:
            content=[]
            for part in message['content']:
                kind=part['type']
                if kind=='text':content.append({'type':'text','text':part['text']})
                elif kind=='image':
                    images.append(self.square(media.image(paths[part['blob_id']],self.context)))
                    content.append({'type':'image'})
                elif kind=='video':
                    frames,timestamps=media.video(paths[part['blob_id']],self.context,frames=4,time_range=part.get('range'),stream_index=part.get('stream'))
                    videos.append(np.stack([np.asarray(self.square(frame)) for frame in frames]))
                    metadata.append(VideoMetadata(total_num_frames=len(frames),fps=1.0,frames_indices=timestamps))
                    content.append({'type':'video'})
                else:raise Fault('UNSUPPORTED_MODALITY','This Qwen package accepts text, images and visual video frames')
            clean.append({'role':message['role'],'content':content})
        if len(images)+len(videos)>4:raise Fault('INPUT_LIMIT','Qwen visual profile accepts at most four media parts')
        prompt=self.processor.apply_chat_template(clean,tokenize=False,add_generation_prompt=True)
        options={'text':[prompt],'return_tensors':'pt','return_mm_token_type_ids':True,'padding':False,'truncation':False}
        if images:options.update(images=images,images_kwargs={'do_resize':False})
        if videos:options.update(videos=videos,videos_kwargs={'do_resize':False,'do_sample_frames':False,'video_metadata':metadata})
        with torch.inference_mode():prepared=self.processor(**options)
        if prepared['input_ids'].shape[1]>self.settings['max_input_tokens']:raise Fault('TOKEN_LIMIT','Input exceeds the certified Qwen context length')
        position,delta=self.positions(prepared['input_ids'],prepared['mm_token_type_ids'],image_grid_thw=prepared.get('image_grid_thw'),video_grid_thw=prepared.get('video_grid_thw'),attention_mask=prepared.get('attention_mask'))
        self.context.transforms.append({'type':'qwen3vl_processor','image_size':[256,256],'resize':'bicubic_white_letterbox_v1','video_frames':4 if videos else 0,'audio_used':False,'input_tokens':prepared['input_ids'].shape[1],'implementation':'transformers.Qwen3VLProcessor','device':'cpu'})
        return {k:v.numpy() for k,v in prepared.items() if isinstance(v,torch.Tensor)},position.numpy(),int(delta.item())

    def forward(self,prepared,positions,past=None):
        ids=prepared['input_ids'].astype(np.int64)
        output=self.run('embedding',{'input_ids':ids,'position_ids':positions.astype(np.int64)})
        hidden=output['hidden_states'];deep=[np.zeros_like(hidden) for i in range(3)]
        for key,token_id in [('pixel_values',self.config.image_token_id),('pixel_values_videos',self.config.video_token_id)]:
            if key not in prepared:continue
            pixels=prepared[key].astype(np.float32)
            if pixels.shape[0]%256 or pixels.shape[1]!=1536:raise Fault('PROFILE_MISMATCH','Visual input differs from the certified grid')
            values=[self.run('vision',{'pixel_values':pixels[i:i+256]}) for i in range(0,len(pixels),256)]
            positions_mask=ids==token_id
            features=np.concatenate([v['visual_embeddings'] for v in values])
            if int(positions_mask.sum())!=len(features):raise Fault('PROFILE_MISMATCH','Visual placeholders differ from encoded features')
            hidden[positions_mask]=features
            for i in range(3):deep[i][positions_mask]=np.concatenate([v[f'deepstack_{i}'] for v in values])
        previous=0 if past is None else past[0].shape[2]
        length=ids.shape[1]
        mask=np.where(np.arange(previous+length)[None,:]<=np.arange(previous,previous+length)[:,None],0,np.finfo(np.float32).min).astype(np.float32)[None,None]
        present=[]
        for group in range(7):
            inputs={'hidden_states':hidden,'rotary_cos':output['rotary_cos'],'rotary_sin':output['rotary_sin'],'attention_mask':mask}
            if group==0:inputs.update({f'deepstack_{i}':deep[i] for i in range(3)})
            for layer in range(group*4,group*4+4):
                for offset,kind in enumerate(('key','value')):inputs[f'past_{layer}_{kind}']=past[layer*2+offset] if past is not None else np.zeros((1,8,0,128),dtype=np.float32)
            value=self.run(f'decoder_{group}',inputs);hidden=value['output_hidden']
            present.extend(value[f'present_{layer}_{kind}'] for layer in range(group*4,group*4+4) for kind in ('key','value'))
        return self.run('output',{'hidden_states':hidden}),present

    def process(self,request,paths):
        if request['task']=='embedding':
            vectors=[]
            for item in request['input']['items']:
                messages=[{'role':'system','content':[{'type':'text','text':self.settings['instruction']}]},{'role':'user','content':item['parts']}]
                prepared,positions,delta=self.prepare_messages(messages,paths)
                output,_=self.forward(prepared,positions)
                vectors.append(normalized(output['last_hidden'][:,0,:])[0].tolist())
            return {'task':'embedding','vectors':vectors,'dimension':2048}
        if request['task']!='generation':raise Fault('UNSUPPORTED_TASK','Qwen package task differs from request')
        options=request.get('options',{})
        if options.get('temperature',0)!=0:raise Fault('UNSUPPORTED_OPTION','This certified generation procedure is greedy; temperature must be zero')
        maximum=options.get('max_new_tokens',128)
        if not 1<=maximum<=self.settings['max_output_tokens']:raise Fault('TOKEN_LIMIT','Requested generation exceeds the certified token limit')
        messages=[{'role':m['role'],'content':m['parts']} for m in request['input']['messages']]
        prepared,positions,delta=self.prepare_messages(messages,paths)
        count=prepared['input_ids'].shape[1];tokens=[];past=None;finish='length'
        for index in range(maximum):
            output,past=self.forward(prepared,positions,past)
            token=int(np.argmax(output['logits'][0,-1]))
            if token in self.eos:finish='stop';break
            tokens.append(token)
            prepared={'input_ids':np.asarray([[token]],dtype=np.int64)}
            positions=np.full((3,1,1),count+index+delta,dtype=np.int64)
        text=self.processor.tokenizer.decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        return {'task':'generation','text':text,'usage':{'input_tokens':count,'output_tokens':len(tokens)},'finish_reason':finish}

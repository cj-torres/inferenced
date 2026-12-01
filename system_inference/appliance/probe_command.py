"""Bounded media header inspection before expensive model placement."""
import argparse,json
from pathlib import Path
import time
from .media import Context,probe,CODECS
from .catalogue import atomic_json
from ..protocol import Fault


def main():
    p=argparse.ArgumentParser();p.add_argument('--request',required=True);p.add_argument('--output',required=True);args=p.parse_args()
    request=json.loads(Path(args.request).read_text());context=Context(time.monotonic()+60);results=[]
    try:
        for value in request:
            path=value['path'];part=value['part'];kind=part['type']
            if kind=='image':
                from PIL import Image
                with Image.open(path) as image:
                    if image.format not in ('JPEG','PNG','WEBP') or getattr(image,'n_frames',1)!=1:raise Fault('UNSUPPORTED_FORMAT','Expected a supported still image')
                    width,height=image.size
                    if width*height>32_000_000:raise Fault('INPUT_LIMIT','Image exceeds pixel limit')
                    context.reserve(width*height*(24 if image.mode in ('RGBA','LA','P') else 16))
                    results.append({'type':'image','width':width,'height':height})
            else:
                info=probe(path,context)
                modality='audio' if kind=='audio' or part.get('use')=='audio' else 'video'
                selected=part.get('track',part.get('audio_track')) if modality=='audio' else part.get('stream')
                streams=[s for s in info['streams'] if s['codec_type']==modality and (selected is None or s['index']==selected)]
                if len(streams)!=1:raise Fault('AMBIGUOUS_INPUT','Select one media stream')
                stream=streams[0]
                if stream['codec_name'] not in CODECS[modality]:raise Fault('UNSUPPORTED_FORMAT','Media codec is unsupported')
                start,end=(part['range']['start_seconds'],part['range']['end_seconds']) if 'range' in part else (0,info['duration'])
                if not 0<=start<end<=info['duration']+.001:raise Fault('INPUT_LIMIT','Range exceeds source duration')
                if modality=='audio':
                    if not 1<=int(stream.get('channels',0))<=2:raise Fault('UNSUPPORTED_FORMAT','Audio channel layout is unsupported')
                    context.reserve(int((end-start+1)*16000)*12)
                    results.append({'type':'audio','seconds':end-start,'channels':int(stream['channels']),'codec':stream['codec_name']})
                else:
                    if info['duration']>60:raise Fault('INPUT_LIMIT','Video exceeds source duration limit')
                    width,height=stream.get('width',0),stream.get('height',0)
                    if width<=0 or height<=0 or width*height>32_000_000:raise Fault('INPUT_LIMIT','Video exceeds resolution limit')
                    context.reserve(width*height*3*7)
                    results.append({'type':'video','seconds':end-start,'width':width,'height':height,'frames':4,'codec':stream['codec_name']})
        atomic_json(args.output,{'media':results,'decoded_reservation_bytes':context.decoded_bytes})
    except Exception as error:
        fault=error if isinstance(error,Fault) else Fault('UNSUPPORTED_FORMAT','Media header could not be decoded')
        atomic_json(args.output,{'error':fault.public()})


if __name__=='__main__':main()

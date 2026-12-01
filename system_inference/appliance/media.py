"""Bounded offline media decoding; invoked inside an isolated worker."""
from __future__ import annotations
import io
import json
import math
import os
from pathlib import Path
import selectors
import subprocess
import time
import warnings
import numpy as np
from ..protocol import Fault

CODECS = {'audio': {'pcm_s16le','pcm_s24le','pcm_s32le','pcm_f32le','pcm_f64le','pcm_u8','flac','mp3','vorbis','opus','aac'},
          'video': {'h264','vp9'}}
FORMATS = {'wav','flac','mp3','ogg','mov','mp4','m4a','3gp','3g2','mj2','matroska','webm'}


class Context:
    def __init__(self, deadline, cancelled=lambda: False):
        self.deadline, self.cancelled = deadline, cancelled
        self.transforms = []
        self.decoded_bytes = 0

    def reserve(self, amount):
        # Conservative cumulative admission leaves 64 MiB for model-specific
        # preparation. Copies and decoder buffers count before allocation.
        if type(amount) is not int or amount < 0 or self.decoded_bytes+amount > 448*1024**2:
            raise Fault('INPUT_LIMIT', 'Aggregate decoded input exceeds its memory budget')
        self.decoded_bytes += amount

    def check(self):
        if self.cancelled():
            raise Fault('CANCELLED', 'Input processing cancelled')
        if time.monotonic() >= self.deadline:
            raise Fault('DEADLINE_EXCEEDED', 'Input processing deadline exceeded')


def run(command, context, maximum):
    """Bound stdout while draining, and terminate only the owned decoder."""
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL, start_new_session=True)
    output = bytearray()
    try:
        os.set_blocking(process.stdout.fileno(), False)
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            while True:
                context.check()
                events = selector.select(.05)
                if events:
                    chunk = os.read(process.stdout.fileno(), 65536)
                    if not chunk:
                        break
                    if len(output)+len(chunk) > maximum:
                        raise Fault('INPUT_LIMIT', 'Decoded input exceeds its byte budget')
                    output.extend(chunk)
                elif process.poll() is not None:
                    break
        status = process.wait(timeout=max(.01, min(2, context.deadline-time.monotonic())))
        if status:
            raise Fault('UNSUPPORTED_FORMAT', 'Media decoder could not read this input')
        return bytes(output)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        process.stdout.close()


def probe(path, context):
    raw = run(['/usr/bin/ffprobe', '-v','error','-protocol_whitelist','file,pipe',
               '-format_whitelist','wav,flac,mp3,ogg,mov,matroska,webm',
               '-show_entries','stream=index,codec_name,codec_type,width,height,sample_rate,channels,duration,avg_frame_rate:stream_side_data=rotation:stream_tags=rotate:format=format_name,duration',
               '-of','json', str(path)], context, 1024**2)
    try:
        data = json.loads(raw)
        streams = data['streams']
        formats = set(data['format']['format_name'].split(','))
        duration = float(data['format'].get('duration', max((float(s.get('duration',0)) for s in streams), default=0)))
    except (ValueError, KeyError, TypeError):
        raise Fault('UNSUPPORTED_FORMAT', 'Media metadata is incomplete') from None
    if not formats <= FORMATS or not 1 <= len(streams) <= 16 or not math.isfinite(duration) or not 0 < duration <= 600:
        raise Fault('INPUT_LIMIT', 'Media container, duration or stream count is unsupported')
    return {'streams': streams, 'duration': duration, 'formats': sorted(formats)}


def image(path, context):
    from PIL import Image, ImageOps

    Image.MAX_IMAGE_PIXELS = 32_000_000
    warnings.simplefilter('error', Image.DecompressionBombWarning)
    context.check()
    try:
        with Image.open(path) as source:
            if source.format not in ('JPEG','PNG','WEBP') or getattr(source,'n_frames',1) != 1:
                raise Fault('UNSUPPORTED_FORMAT', 'Expected JPEG, PNG or still WebP')
            width, height = source.size
            if width*height > 32_000_000:
                raise Fault('INPUT_LIMIT', 'Image exceeds its pixel budget')
            context.reserve(width*height*(24 if source.mode in ('RGBA','LA','P') else 16))
            orientation = source.getexif().get(274,1)
            result = ImageOps.exif_transpose(source)
            if result.mode in ('RGBA','LA') or result.mode == 'P' and 'transparency' in result.info:
                rgba = result.convert('RGBA')
                base = Image.new('RGBA',rgba.size,(255,255,255,255))
                result = Image.alpha_composite(base,rgba).convert('RGB')
            else:
                result = result.convert('RGB')
            result.load()
    except Fault:
        raise
    except (OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise Fault('UNSUPPORTED_FORMAT', 'Image decoding failed') from None
    context.transforms.append({'type':'image','source_size':[width,height],'orientation':orientation,'alpha_background':'white','output_mode':'RGB'})
    context.check()
    return result


def audio(path, context, *, sample_rate=16000, time_range=None, track=None, max_seconds=None):
    metadata = probe(path, context)
    streams = [s for s in metadata['streams'] if s['codec_type'] == 'audio']
    if track is not None:
        streams = [s for s in streams if s['index'] == track]
    if len(streams) != 1:
        raise Fault('AMBIGUOUS_INPUT', 'Select exactly one available audio track')
    stream = streams[0]
    if stream.get('codec_name') not in CODECS['audio'] or not 1 <= int(stream.get('channels',0)) <= 2:
        raise Fault('UNSUPPORTED_FORMAT', 'Audio codec or channel layout is unsupported')
    start, end = (time_range['start_seconds'], time_range['end_seconds']) if time_range else (0,metadata['duration'])
    if not 0 <= start < end <= metadata['duration']+.001:
        raise Fault('INPUT_LIMIT', 'Audio range exceeds actual duration')
    if max_seconds is not None and end - start > max_seconds:
        raise Fault('INPUT_LIMIT', f'Audio selection exceeds {max_seconds} seconds')
    context.reserve(math.ceil((end-start+1)*sample_rate)*4*3)
    command = ['/usr/bin/ffmpeg','-v','error','-threads','1','-protocol_whitelist','file,pipe',
               '-format_whitelist','wav,flac,mp3,ogg,mov,matroska,webm','-i',str(path),'-ss',str(start),'-t',str(end-start),
               '-map','0:'+str(stream['index']),'-vn','-ac','1','-ar',str(sample_rate),'-f','f32le','pipe:1']
    data = run(command, context, min(512*1024**2, math.ceil((end-start+1)*sample_rate)*4))
    samples = np.frombuffer(data, dtype='<f4')
    if not samples.size or not np.isfinite(samples).all():
        raise Fault('UNSUPPORTED_FORMAT', 'Audio decoder produced invalid samples')
    context.transforms.append({'type':'audio','source_sample_rate':int(stream['sample_rate']),'source_channels':int(stream['channels']),
                               'sample_rate':sample_rate,'channels':1,'selected_track':stream['index'],'range_seconds':[start,end],'samples':len(samples)})
    return samples


def video(path, context, *, frames=4, time_range=None, stream_index=None):
    from PIL import Image

    metadata = probe(path, context)
    if metadata['duration'] > 60 or not 1 <= frames <= 32:
        raise Fault('INPUT_LIMIT', 'Video exceeds its duration/frame budget')
    streams = [s for s in metadata['streams'] if s['codec_type'] == 'video']
    if stream_index is not None:
        streams = [s for s in streams if s['index'] == stream_index]
    if len(streams) != 1:
        raise Fault('AMBIGUOUS_INPUT', 'Select exactly one video stream')
    stream = streams[0]
    width, height = stream.get('width',0),stream.get('height',0)
    if stream.get('codec_name') not in CODECS['video'] or not width or not height or width*height > 32_000_000 or width*height*3*frames > 512*1024**2:
        raise Fault('INPUT_LIMIT', 'Video codec/resolution exceeds the decode profile')
    source_size=[width,height]
    rotations=[v['rotation'] for v in stream.get('side_data_list',[]) if 'rotation' in v]
    rotation=float(rotations[0] if rotations else stream.get('tags',{}).get('rotate',0))
    if not math.isfinite(rotation) or abs(rotation/90-round(rotation/90))>.0001:raise Fault('UNSUPPORTED_FORMAT','Video rotation is outside the supported orientation profile')
    if round(rotation/90)%2:width,height=height,width
    start, end = (time_range['start_seconds'],time_range['end_seconds']) if time_range else (0,metadata['duration'])
    if not 0 <= start < end <= metadata['duration']+.001:
        raise Fault('INPUT_LIMIT', 'Video range exceeds actual duration')
    # Midpoints avoid ambiguous end-of-stream selection. This is a pinned recipe policy.
    timestamps = np.linspace(start,end,frames,endpoint=False)+(end-start)/(2*frames)
    context.reserve(width*height*3*(frames+3))
    result = []
    for timestamp in timestamps:
        command = ['/usr/bin/ffmpeg','-v','error','-threads','1','-protocol_whitelist','file,pipe',
                   '-format_whitelist','mov,matroska,webm','-ss',str(float(timestamp)),'-i',str(path),
                   '-map','0:'+str(stream['index']),'-frames:v','1','-an','-pix_fmt','rgb24','-f','rawvideo','pipe:1']
        raw = run(command,context,width*height*3)
        if len(raw) != width*height*3:
            raise Fault('UNSUPPORTED_FORMAT', 'Video could not supply requested frame')
        result.append(Image.frombytes('RGB',(width,height),raw))
    context.transforms.append({'type':'video','selected_stream':stream['index'],'audio_used':False,
                               'source_size':source_size,'decoded_size':[width,height],'rotation_degrees':rotation,'sampling':'uniform_midpoints_v1','timestamps_seconds':timestamps.tolist()})
    return result,timestamps.tolist()

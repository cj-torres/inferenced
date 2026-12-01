"""Exercise the installed decoders with actual encoded files, not mocked arrays."""
import subprocess
import time
import pytest

np = pytest.importorskip("numpy", reason="Media worker tests require NumPy")
Image = pytest.importorskip("PIL.Image", reason="Media worker tests require Pillow")
from system_inference.appliance import media
from system_inference.protocol import Fault


def context():return media.Context(time.monotonic()+30)


def encode(*args):
    from pathlib import Path
    if not Path("/usr/bin/ffmpeg").is_file():
        pytest.skip("Media codec tests require ffmpeg")
    subprocess.run(['/usr/bin/ffmpeg','-v','error','-y','-threads','1',*map(str,args)],check=True,timeout=20,capture_output=True)


@pytest.mark.parametrize('suffix', ['png','jpg','webp'])
def test_still_images_are_decoded_and_normalized(tmp_path,suffix):
    path=tmp_path/('image.'+suffix)
    Image.new('RGB',(37,19),(241,32,16)).save(path)
    decoded=media.image(path,context())
    assert decoded.mode=='RGB' and decoded.size==(37,19)
    assert np.asarray(decoded)[0,0,0]>230


def test_alpha_orientation_animation_and_corruption(tmp_path):
    path=tmp_path/'transparent.png'
    Image.new('RGBA',(4,2),(0,0,0,0)).save(path)
    assert tuple(np.asarray(media.image(path,context()))[0,0])==(255,255,255)
    path=tmp_path/'rotated.jpg';im=Image.new('RGB',(10,20));exif=im.getexif();exif[274]=6;im.save(path,exif=exif)
    assert media.image(path,context()).size==(20,10)
    path=tmp_path/'animation.webp';im.save(path,save_all=True,append_images=[Image.new('RGB',(10,20),'red')],duration=50,loop=0)
    with pytest.raises(Fault):media.image(path,context())
    path.write_bytes(b'not an image')
    with pytest.raises(Fault):media.image(path,context())


@pytest.mark.parametrize('suffix,codec', [('wav','pcm_s16le'),('flac','flac'),('mp3','libmp3lame'),('ogg','libvorbis'),('opus','libopus'),('m4a','aac')])
def test_audio_codecs_decode_resample_and_select_range(tmp_path,suffix,codec):
    path=tmp_path/('audio.'+suffix)
    encode('-f','lavfi','-i','sine=frequency=440:sample_rate=44100:duration=1','-ac','2','-c:a',codec,path)
    ctx=context();samples=media.audio(path,ctx,time_range={'start_seconds':.2,'end_seconds':.7})
    assert 7900<=len(samples)<=8100 and np.isfinite(samples).all()
    assert .02<float(np.sqrt(np.mean(samples**2)))<.2
    assert ctx.transforms[-1]['channels']==1 and ctx.transforms[-1]['sample_rate']==16000


@pytest.mark.parametrize('suffix,video,audio', [('mp4','libx264','aac'),('mov','libx264','aac'),('webm','libvpx-vp9','libopus')])
def test_video_frame_selection_and_explicit_audio(tmp_path,suffix,video,audio):
    path=tmp_path/('video.'+suffix)
    encode('-f','lavfi','-i','testsrc2=size=64x48:rate=10:duration=1','-f','lavfi','-i','sine=frequency=440:duration=1','-c:v',video,'-c:a',audio,'-shortest',path)
    ctx=context();frames,times=media.video(path,ctx,frames=2)
    assert len(frames)==2 and frames[0].size==(64,48) and 0<times[0]<times[1]<1.1
    assert ctx.transforms[-1]['audio_used'] is False
    samples=media.audio(path,context())
    assert len(samples)>15000


def test_cancel_and_limits_are_enforced_before_decode(tmp_path):
    path=tmp_path/'input.png';Image.new('RGB',(2,2)).save(path)
    with pytest.raises(Fault) as error:media.image(path,media.Context(time.monotonic()+5,lambda:True))
    assert error.value.code=='CANCELLED'
    with pytest.raises(Fault) as error:media.image(path,media.Context(time.monotonic()-1))
    assert error.value.code=='DEADLINE_EXCEEDED'


def test_aggregate_decode_budget_is_checked_before_allocation():
    from system_inference.appliance.media import Context
    from system_inference.protocol import Fault
    import time
    ctx=Context(time.monotonic()+10)
    ctx.reserve(400*1024**2)
    with pytest.raises(Fault) as failure:ctx.reserve(49*1024**2)
    assert failure.value.code=='INPUT_LIMIT'
    assert ctx.decoded_bytes==400*1024**2


def test_video_rotation_metadata_preserves_orientation(tmp_path):
    import subprocess,time
    from system_inference.appliance.media import Context,video
    source=tmp_path/'source.mp4';rotated=tmp_path/'rotated.mp4'
    subprocess.run(['ffmpeg','-nostdin','-v','error','-f','lavfi','-i','color=c=red:s=80x40:r=4:d=1','-c:v','libx264','-pix_fmt','yuv420p',str(source)],check=True)
    subprocess.run(['ffmpeg','-nostdin','-v','error','-display_rotation','90','-i',str(source),'-c','copy',str(rotated)],check=True)
    context=Context(time.monotonic()+10);images,_=video(rotated,context,frames=1)
    assert images[0].size==(40,80)
    assert context.transforms[-1]['source_size']==[80,40] and abs(context.transforms[-1]['rotation_degrees'])==90

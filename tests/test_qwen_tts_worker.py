import json
import wave

import pytest

worker = pytest.importorskip("hf_infget.qwen_tts_worker")


def test_read_voice_checks_rate_width_and_duration(tmp_path):
    np = pytest.importorskip('numpy')
    path = tmp_path/'clip.wav'
    waveforms = [(16000,24000),(24000,10),(24000,240001)]
    for rate,n in waveforms:
        with wave.open(str(path),'wb') as wav:
            wav.setparams((1,2,rate,0,'NONE',''))
            wav.writeframes(b'\x00\x00'*n)
        with pytest.raises(ValueError,match='one-to-ten second'):
            worker.read_voice(path)
    path.unlink()
    supplied = np.sin(np.arange(24000)*.05).astype(np.float32)/3
    worker.write_wav(path,supplied)
    np.testing.assert_allclose(worker.read_voice(path),supplied,atol=6e-5,rtol=0)
    with pytest.raises(FileExistsError):
        worker.write_wav(path,supplied)


def test_inference_requires_reference_and_new_output(tmp_path):
    pytest.importorskip('numpy')
    out = tmp_path/'existing.wav'
    out.write_bytes(b'keep')
    with pytest.raises(ValueError,match='new WAV'):
        worker.synthesize(tmp_path,out,text='Hello.',reference=tmp_path/'voice.wav')
    assert out.read_bytes() == b'keep'
    with pytest.raises(SystemExit):
        worker.main([str(tmp_path),'--output',str(tmp_path/'new.wav'),'--text','Hello.'])


def test_decoder_keeps_only_real_frames_and_rejects_bad_ids(monkeypatch,tmp_path):
    np = pytest.importorskip('numpy')
    seen = []
    class Decoder:
        def run(self, names, inputs):
            seen.append(inputs['audio_codes'])
            return [np.arange(48000,dtype=np.float32).reshape(1,1,48000)]
    monkeypatch.setattr(worker,'session',lambda *args:Decoder())
    ids = np.arange(16*3,dtype=np.int64).reshape(3,16)
    output = worker.decode(tmp_path,ids)
    assert output.shape == (3*1920,)
    assert seen[0].shape == (1,25,16)
    np.testing.assert_array_equal(seen[0][0,-1],ids[-1])
    for bad in (np.zeros((26,16),np.int64),np.full((4,16),2048,np.int64),ids.astype('float32')):
        with pytest.raises(ValueError):
            worker.decode(tmp_path,bad)


def test_reviewed_build_rejects_unrelated_receipts(tmp_path):
    (tmp_path/'build-receipt.json').write_text(json.dumps({'repository':worker.REPOSITORY,'revision':'main','method':'qwen3-tts'}))
    with pytest.raises(ValueError,match='ranked Qwen3-TTS'):
        worker.checked_bundle(tmp_path)

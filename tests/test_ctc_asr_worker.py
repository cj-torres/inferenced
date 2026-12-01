"""The optional acoustic worker obeys CTC blank, normalization and speech request limits."""
import pytest

pytest.importorskip('inferenced_recipe_ctc_asr')
import numpy as np
from inferenced_recipe_ctc_asr.cases import cases
from inferenced_recipe_ctc_asr.pipeline import Wav2Vec2CTC, decode, normalize
from system_inference.appliance import ctc_asr
from system_inference.appliance.validation import model_request
from system_inference.protocol import Fault


def test_ctc_greedy_grouping_and_delimiters():
    vocabulary = {0:'<pad>', 1:'a', 2:'|', 3:'あ'}
    assert decode([2, 1, 1, 0, 1, 2, 3, 3, 2], vocabulary, 0) == 'aa あ'
    assert decode([0, 0, 0], vocabulary, 0) == ''


@pytest.mark.parametrize('language', ['ja', 'pt'])
def test_speech_inputs_and_limits(language):
    suite = cases(language)
    assert suite['speech'].dtype == np.float32 and .1 < np.max(np.abs(suite['speech']))
    assert np.array_equal(suite['range'], suite['speech'][16000:48000])
    assert not np.any(normalize(suite['silence']))
    values = normalize(suite['speech'])[0]
    assert abs(values.mean()) < 1e-6 and abs(values.var()-1) < .01
    worker = object.__new__(Wav2Vec2CTC)
    kind = 'wav2vec2-ctc-' + language
    settings = ctc_asr.specifications()[kind]['settings']
    worker.settings = settings
    for length in (399, 160001):
        with pytest.raises(Fault, match='25 milliseconds'):
            worker.logits(np.zeros(length, np.float32))
    model = {'recipe':kind+'.v1', 'task':'transcription', 'contract':{'settings':settings}}
    request = {'task':'transcription', 'input':{'items':[{'parts':[{'type':'audio','blob_id':'test'}]}]}}
    assert model_request({**request, 'options':{'language':language}}, model)
    for options in ({'language':'en'},{'timestamps':True}):
        with pytest.raises(Fault, match='checkpoint language'):
            model_request({**request, 'options':options}, model)


def test_reject_changed_checkpoint_and_vocabulary():
    for kind, profile in ctc_asr.PROFILES.items():
        assert ctc_asr.match({'architectures':['Wav2Vec2ForCTC']}, profile['assets']['config.json']) == kind
        ctc_asr.check_files(kind, profile['assets'])
        with pytest.raises(Fault, match='reviewed source'):
            ctc_asr.check_files(kind, {**profile['assets'], 'pytorch_model.bin':'0'*64})

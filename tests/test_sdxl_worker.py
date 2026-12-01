import json
from types import SimpleNamespace

import pytest

sdxl = pytest.importorskip("hf_infget.sdxl_worker")


CONFIG = {'_class_name':'EulerDiscreteScheduler', 'beta_schedule':'scaled_linear', 'timestep_spacing':'leading',
          'prediction_type':'epsilon', 'interpolation_type':'linear', 'num_train_timesteps':1000,
          'use_karras_sigmas':False, 'steps_offset':1, 'beta_start':.00085, 'beta_end':.012, 'trained_betas':None}


def test_leading_scaled_linear_euler_matches_diffusers():
    np = pytest.importorskip('numpy')
    timesteps, sigmas = sdxl.euler_schedule(CONFIG,4)
    assert timesteps.tolist() == [751,501,251,1]
    # Diffusers EulerDiscreteScheduler.from_config(pinned_config).set_timesteps(4).
    np.testing.assert_allclose(sigmas,[4.116699,1.623693,.698399,.04131448,0],atol=2e-6,rtol=0)
    with pytest.raises(ValueError,match='Unsupported'):
        sdxl.euler_schedule({**CONFIG,'prediction_type':'v_prediction'},4)


def test_positive_negative_guidance_and_microconditioning(monkeypatch,tmp_path):
    np = pytest.importorskip('numpy')
    inputs = []
    def run(outputs,feeds):
        assert outputs == ['out_sample']
        inputs.append(feeds)
        return [np.full_like(feeds['sample'],float(feeds['text_embeds'][0,0]))]
    monkeypatch.setattr(sdxl,'session',lambda *args: SimpleNamespace(run=run))
    sequence = np.ones((2,77,2048),np.float32)
    pooled = np.array([[1],[3]],np.float32)
    initial = np.ones((1,4,8,16),np.float32)
    sigmas = np.array([2,1,0],np.float32)
    result = sdxl.denoise(tmp_path,(sequence,pooled),initial,[501,1],sigmas,512,256,5,1)
    np.testing.assert_allclose(result,np.sqrt(5)-2*(1+5*(3-1)),rtol=1e-6)
    assert [f['timestep'].item() for f in inputs] == [501,501,1,1]
    assert [f['text_embeds'].item() for f in inputs] == [3,1,3,1]
    assert all(f['time_ids'].tolist() == [[256,512,0,0,256,512]] for f in inputs)


def test_zero_unconditional_embeddings_use_both_native_penultimate_layers(monkeypatch,tmp_path):
    np = pytest.importorskip('numpy')
    def make(root,name,threads):
        two = name == 'text_encoder_2'
        def run(outputs,feeds):
            assert feeds['input_ids'].shape == (1,77)
            assert feeds['input_ids'].dtype == (np.int64 if two else np.int32)
            assert outputs == (['hidden_states.31','text_embeds'] if two else ['hidden_states.11'])
            hidden = np.ones((1,77,1280 if two else 768),np.float32)
            return [hidden,np.ones((1,1280),np.float32)] if two else [hidden]
        return SimpleNamespace(run=run)
    monkeypatch.setattr(sdxl,'session',make)
    monkeypatch.setattr(sdxl,'token_ids',lambda *args:np.ones((1,77),np.int64))
    hidden,pooled = sdxl.conditioning(tmp_path,'lighthouse',None,1)
    assert hidden.shape == (2,77,2048) and pooled.shape == (2,1280)
    assert np.all(hidden[0] == 0) and np.all(pooled[0] == 0)
    assert np.all(hidden[1] == 1) and np.all(pooled[1] == 1)


def test_worker_requires_pinned_build_and_checks_first_party_inventory(tmp_path):
    (tmp_path/'build-receipt.json').write_text(json.dumps({'method':'upstream-onnx','repository':sdxl.REPOSITORY,
                                                          'revision':'different'}))
    with pytest.raises(ValueError,match='reviewed SDXL'):
        sdxl.checked_bundle(tmp_path)
    (tmp_path/'build-receipt.json').write_text(json.dumps({'method':'upstream-onnx','repository':sdxl.REPOSITORY,
                                                          'revision':sdxl.REVISION,'source_files':[]}))
    with pytest.raises(FileNotFoundError):
        sdxl.checked_bundle(tmp_path)

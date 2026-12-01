"""Offline regression for Chronos patch layout, missing values, quantile axes and fixtures."""
import json
import math

import pytest

forecast = pytest.importorskip('hf_infget.forecast_worker')
torch = pytest.importorskip('torch')
pytest.importorskip('onnxruntime')
pytest.importorskip('chronos')


@pytest.mark.parametrize('family', ['bolt', 'chronos2'])
def test_forecast_quantiles_match_tiny_native_checkpoint(tmp_path, family):
    from chronos.chronos2.config import Chronos2CoreConfig
    from chronos.chronos2.model import Chronos2Model
    from chronos.chronos_bolt import ChronosBoltModelForForecasting
    from transformers import T5Config

    dims = dict(d_model=32, d_kv=8, d_ff=64, num_heads=4, num_layers=1, dropout_rate=0)
    task = dict(context_length=64, input_patch_size=16, input_patch_stride=16, use_reg_token=True,
                quantiles=[i/10 for i in range(1,10)])
    if family == 'bolt':
        config = T5Config(**dims, decoder_start_token_id=0, num_decoder_layers=1,
                          chronos_config={**task, 'prediction_length':16},
                          chronos_pipeline_class='ChronosBoltPipeline')
        model_class = ChronosBoltModelForForecasting
    else:
        config = Chronos2CoreConfig(**dims, chronos_config={**task,'output_patch_size':16,'max_output_patches':4,
                                                            'use_arcsinh':True},
                                    chronos_pipeline_class='Chronos2Pipeline')
        model_class = Chronos2Model
    torch.manual_seed(42)
    source, output = tmp_path/'source', tmp_path/'output'
    output.mkdir()
    model_class(config).save_pretrained(source)
    report = forecast.build(source, output)
    assert report['forecast']['shape'] == [1,16,3]
    assert report['forecast']['quantiles'] == [0.1,0.5,0.9]
    assert 'missing-observations' in report['maximum_absolute_errors']
    reference = json.loads((output/'forecast-reference.json').read_text())
    assert reference['reference'] == report['reference']
    assert [case['name'] for case in reference['cases']] == [k for k in forecast.qualification_histories() if k != 'missing-observations']
    for case in reference['cases']:
        assert len(case['history']) == 64 and all(math.isfinite(v) for v in case['history'])
        assert len(case['forecast_quantiles']) == 16
        assert all(len(step) == 3 and all(math.isfinite(v) for v in step) for step in case['forecast_quantiles'])

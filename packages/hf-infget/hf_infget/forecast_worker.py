"""Build a bounded univariate CPU forecast graph and compare it with the native pipeline."""
from importlib.metadata import version
import json
from pathlib import Path


HISTORY = 64
HORIZON = 16
QUANTILES = [0.1, 0.5, 0.9]


def qualification_histories():
    import numpy as np
    step = np.arange(HISTORY, dtype=np.float32)
    return {'trend':(step * 0.125 - 2.0)[None, :],
            'seasonal':(np.sin(step * 0.31) + np.cos(step * 0.1) * 0.5)[None, :],
            'constant':np.full((1, HISTORY), 2.5, dtype=np.float32),
            'step-change':np.where(step < 35, np.float32(-1), np.float32(3))[None, :],
            'short-cycle':np.sin(step * np.float32(1.19))[None, :],
            'sawtooth':((step % 11) / 5 - 1)[None, :],
            'decay':np.exp(-step / 14)[None, :],
            'seasonal-trend':(np.sin(step * 0.23) + step / 31)[None, :],
            'missing-observations':np.where(step % 7 == 0, np.nan, np.sin(step * 0.18))[None, :]}


def build(source: Path, output: Path) -> dict:
    import numpy as np
    import onnxruntime as ort
    import torch
    from chronos import Chronos2Pipeline, ChronosBoltPipeline
    from torch.onnx.symbolic_helper import parse_args

    if version('chronos-forecasting') != '2.3.2':
        raise ValueError('The forecast builder requires chronos-forecasting 2.3.2')
    family = json.loads((source / 'config.json').read_text())['architectures']
    if family == ['Chronos2Model']:
        pipeline_class = Chronos2Pipeline
    elif family == ['ChronosBoltModelForForecasting']:
        pipeline_class = ChronosBoltPipeline
    else:
        raise ValueError('Unrecognized forecasting architecture')
    torch.set_num_threads(2)
    pipe = pipeline_class.from_pretrained(str(source), local_files_only=True, device_map='cpu', dtype=torch.float32)
    pipe.model.eval()

    class Forecast(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = pipe.model
            self.register_buffer('indices', torch.tensor([pipe.quantiles.index(q) for q in QUANTILES]))

        def forward(self, history):
            result = self.encoder(context=history).quantile_preds
            return torch.index_select(result[:, :, :HORIZON], 1, self.indices).transpose(1, 2)

    # Torch's legacy exporter lacks these operators. All standardization in the
    # source model uses float32 values and an explicit last-axis nanmean.
    @parse_args('v', 'is', 'i', 'none')
    def nanmean(graph, values, dimensions, keepdims, dtype):
        axes = graph.op('Constant', value_t=torch.tensor(dimensions))
        missing = graph.op('IsNaN', values)
        clean = graph.op('Where', missing, graph.op('Constant', value_t=torch.tensor(0.0)), values)
        count = graph.op('Cast', graph.op('Not', missing), to_i=1)
        return graph.op('Div', graph.op('ReduceSum', clean, axes, keepdims_i=keepdims),
                        graph.op('ReduceSum', count, axes, keepdims_i=keepdims))

    def embedding(graph, weight, indices, padding_idx, scale_grad_by_freq, sparse):
        # The register-token index from torch.full can trace as float32.
        return graph.op('Gather', weight, graph.op('Cast', indices, to_i=7), axis_i=0)

    @parse_args('v', 'i', 'i', 'i')
    def unfold(graph, series, axis, length, stride):
        # Both supported models split a two-dimensional history into adjacent
        # patches. Reshape preserves [batch, patch, sample] for the fixed input.
        if axis not in (-1, 1) or length != stride or HISTORY % length:
            raise ValueError('Unexpected Chronos patch shape')
        return graph.op('Reshape', series, graph.op('Constant', value_t=torch.tensor([0, -1, length])))

    symbolics = {'nanmean':nanmean, 'asinh':lambda g,x:g.op('Asinh',x), 'sinh':lambda g,x:g.op('Sinh',x),
                 'embedding':embedding, 'unfold':unfold}
    for name, impl in symbolics.items():
        torch.onnx.register_custom_op_symbolic('aten::' + name, impl, 17)
    histories = qualification_histories()
    try:
        torch.onnx.export(Forecast().eval(), (torch.from_numpy(histories['trend']),), str(output/'forecast.onnx'),
                          opset_version=17, dynamo=False, input_names=['history'], output_names=['forecast_quantiles'])
    finally:
        for name in symbolics:
            torch.onnx.unregister_custom_op_symbolic('aten::' + name, 17)

    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 2
    settings.inter_op_num_threads = 1
    session = ort.InferenceSession(str(output/'forecast.onnx'), settings, providers=['CPUExecutionProvider'])
    observed = {}
    engine = f'{pipeline_class.__name__}.predict_quantiles'
    fixtures = []
    with torch.inference_mode():
        for name, values in histories.items():
            history = torch.from_numpy(values)
            # Chronos-2 accepts [series, variate, time] in the public pipeline.
            reference_input = history.unsqueeze(1) if pipeline_class is Chronos2Pipeline else history
            expected, _ = pipe.predict_quantiles(inputs=reference_input, prediction_length=HORIZON,
                                                  quantile_levels=QUANTILES)
            if isinstance(expected, list):
                expected, = expected
            baseline = expected.detach().cpu().numpy()
            actual, = session.run(['forecast_quantiles'], {'history':values})
            if (actual.shape != (1,HORIZON,len(QUANTILES)) or actual.shape != baseline.shape
                    or not np.isfinite(actual).all() or not np.isfinite(baseline).all()
                    or not np.allclose(actual, baseline, atol=2e-4, rtol=2e-4)):
                raise ValueError(f'Native and ONNX forecasts differ for {name}')
            observed[name] = float(np.abs(actual-baseline).max())
            if np.isfinite(values).all():
                fixtures.append({'name':name, 'history':values[0].tolist(), 'forecast_quantiles':baseline[0].tolist()})
    (output/'forecast-reference.json').write_text(json.dumps({'reference':engine, 'cases':fixtures}, allow_nan=False))
    return {'reference':engine,
            'software':{name:version(name) for name in ('chronos-forecasting','torch','transformers')},
            'history':{'name':'history','shape':[1,HISTORY],'dtype':'float32','missing':'NaN'},
            'forecast':{'name':'forecast_quantiles','shape':[1,HORIZON,len(QUANTILES)],'quantiles':QUANTILES},
            'maximum_absolute_errors':observed}

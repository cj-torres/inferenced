"""Tensor overloads run only the selected certified network on the resident backend."""
import json
import shutil
import time
import wave

import pytest

np = pytest.importorskip('numpy')
onnx = pytest.importorskip('onnx')
pytest.importorskip('onnxruntime')

from system_inference.appliance.graph_contracts import certified_graphs
from system_inference.appliance.media import Context
from system_inference.appliance.pipelines import Pipeline
from system_inference.protocol import Fault
from system_inference.registry import hash_file
from system_inference.tensors import from_array


class FixturePipeline(Pipeline):
    def load_processor(self):
        pass


def make_pipeline(tmp_path, graph, role, cls, settings, recipe='fixture.v1'):
    network = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid('', 17)])
    network.ir_version = 9
    path = tmp_path / (graph.name + '.onnx')
    onnx.save(network, path)
    execution = {'execution_id': 'cpu-test', 'model_id': 'model-test', 'artifact_id': 'artifact-test',
                 'device': {'type': 'cpu'}, 'provider': 'CPUExecutionProvider', 'provider_options': {},
                 'graph_optimization': 'ORT_ENABLE_ALL', 'intra_op_threads': 1, 'inter_op_threads': 1}
    variant = {'execution': execution, 'certified': True, 'evidence': {}}
    model = {'model_id': 'model-test', 'artifact_id': 'artifact-test', 'vector_space_id': 'embedding-space', 'recipe': recipe,
             'contract': {'settings': settings}, 'artifact_path': tmp_path, 'networks': {role: path.name},
             'artifact_manifest': [{'path': path.name, 'sha256': hash_file(path)}], 'variants': [variant]}
    result = cls(model, execution)
    result.qualification_shapes = {}
    return result


@pytest.fixture
def pipeline(tmp_path):
    tensor = onnx.helper.make_tensor_value_info
    graph = onnx.helper.make_graph([onnx.helper.make_node('Neg', ['x'], ['y'])], 'negate',
        [tensor('x', onnx.TensorProto.FLOAT, ['batch', 2])],
        [tensor('y', onnx.TensorProto.FLOAT, ['batch', 2])])
    result = make_pipeline(tmp_path, graph, 'encoder', FixturePipeline, {})
    result.context = Context(time.monotonic() + 10)
    result.run('encoder', {'x': np.ones((2, 2), dtype=np.float32)})
    result.model['variants'][0]['evidence']['tensor_graphs'] = certified_graphs(result.model, result)
    result.qualification_shapes = None
    return result


def run(pipeline, name='encoder'):
    request = {'task': 'tensor', 'network': name,
               'input': {'x': {'dtype': 'float32', 'shape': [1, 2], 'values': [3.0, -4.0]}}}
    return pipeline.infer(request, {}, Context(time.monotonic() + 10))


def test_uses_selected_resident_graph(pipeline):
    resident = pipeline.sessions['encoder']
    for _ in range(2):
        result = run(pipeline)
        assert result['outputs'] == {'y': {'dtype': 'float32', 'shape': [1, 2], 'values': [-3.0, 4.0]}}
        assert result['network'] == 'encoder'
        assert set(result['receipt']['effective_placement']) == {'encoder'}
        assert 'vector_space_id' not in result['receipt']
        assert pipeline.sessions['encoder'] is resident
    with pytest.raises(Fault, match='No tensor contract'):
        run(pipeline, 'negate.onnx')


def test_worker_rejects_different_execution_or_changed_graph_signature(pipeline):
    variant = pipeline.model['variants'][0]
    variant['execution'] = {**pipeline.execution, 'execution_id': 'other'}
    with pytest.raises(Fault, match='No tensor contract'):
        run(pipeline)
    variant['execution'] = pipeline.execution
    variant['evidence']['tensor_graphs']['encoder']['outputs']['y']['shape'] = ['batch', 3]
    with pytest.raises(Fault, match='Loaded network differs'):
        run(pipeline)


def test_audio_clip_and_raw_samples_use_the_same_ctc_network(tmp_path):
    ctc = pytest.importorskip('inferenced_recipe_ctc_asr.pipeline')
    if not all(shutil.which(name) for name in ('ffmpeg', 'ffprobe')):
        pytest.skip('Audio decoding requires ffmpeg and ffprobe')
    helper = onnx.helper
    tensor = helper.make_tensor_value_info
    graph = helper.make_graph([
        helper.make_node('Unsqueeze', ['input_values', 'axis'], ['positive']),
        helper.make_node('Neg', ['positive'], ['negative']),
        helper.make_node('Concat', ['negative', 'positive'], ['logits'], axis=2)
    ], 'audio', [tensor('input_values', onnx.TensorProto.FLOAT, [1, 'samples'])],
       [tensor('logits', onnx.TensorProto.FLOAT, [1, 'samples', 2])],
       [helper.make_tensor('axis', onnx.TensorProto.INT64, [1], [2])])
    settings = {'minimum_samples': 400, 'max_clip_seconds': 10, 'sample_rate': 16000, 'language': 'pt'}
    (tmp_path / 'vocab.json').write_text('{"<pad>": 0, "a": 1}')
    worker = make_pipeline(tmp_path, graph, 'model', ctc.Wav2Vec2CTC, settings)
    samples = np.repeat([-8192, 8192], 800).astype('<i2')
    clip = tmp_path / 'sample.wav'
    with wave.open(str(clip), 'wb') as writer:
        writer.setparams((1, 2, 16000, 0, 'NONE', ''))
        writer.writeframes(samples.tobytes())
    request = {'task': 'transcription', 'input': {'items': [{'parts': [{'type': 'audio', 'blob_id': 'clip'}]}]}}
    natural = worker.infer(request, {'clip': clip}, Context(time.monotonic() + 10))
    assert natural['text'] == 'a'
    worker.model['variants'][0]['evidence']['tensor_graphs'] = certified_graphs(worker.model, worker)
    worker.qualification_shapes = None
    normalized = ctc.normalize(samples.astype(np.float32) / 32768.0)
    request = {'task': 'tensor', 'network': 'model', 'input': {'input_values': from_array(normalized)}}
    raw = worker.infer(request, {}, Context(time.monotonic() + 10))['outputs']['logits']
    logits = np.asarray(raw['values']).reshape(raw['shape'])[0]
    assert ctc.decode(logits.argmax(axis=1), worker.vocabulary, worker.blank) == natural['text']


def test_png_and_binary_chw_input_share_one_image_session(tmp_path):
    image_module = pytest.importorskip('inferenced_recipe_siglip2.image_pipeline')
    from PIL import Image
    helper = onnx.helper
    tensor = helper.make_tensor_value_info
    # This fixture's features repeat the RGB channel means, making a numerical
    # check possible independently of both the image and tensor entry points.
    graph = helper.make_graph([
        helper.make_node('ReduceMean', ['pixel_values'], ['channels'], axes=[2, 3], keepdims=0),
        helper.make_node('Tile', ['channels', 'repeats'], ['features'])
    ], 'image', [tensor('pixel_values', onnx.TensorProto.FLOAT, [1, 3, 224, 224])],
       [tensor('features', onnx.TensorProto.FLOAT, [1, 768])],
       [helper.make_tensor('repeats', onnx.TensorProto.INT64, [2], [1, 256])])
    (tmp_path / 'preprocessor_config.json').write_text(json.dumps({
        'image_mean': [0, 0, 0], 'image_std': [1, 1, 1], 'size': {'shortest_edge': 224}}))
    worker = make_pipeline(tmp_path, graph, 'image', image_module.ImageModel, {}, 'dinov2-base.v1')
    image = Image.new('RGB', (224, 224), (255, 0, 0))
    png = tmp_path / 'tile.png'
    image.save(png)
    request = {'task': 'embedding', 'input': {'items': [{'parts': [{'type': 'image', 'blob_id': 'png'}]}]}}
    natural = worker.infer(request, {'png': png}, Context(time.monotonic() + 10))
    worker.model['variants'][0]['evidence']['tensor_graphs'] = certified_graphs(worker.model, worker)
    worker.qualification_shapes = None
    token = 'b_' + 'S' * 24
    dense = np.zeros((1, 3, 224, 224), dtype='<f4')
    dense[:, 0] = 1
    binary = tmp_path / 'pixels.f32'
    dense.tofile(binary)
    envelope = {'dtype': 'float32', 'shape': list(dense.shape), 'blob_id': token}
    request = {'task': 'tensor', 'network': 'image', 'input': {'pixel_values': envelope}}
    result = worker.infer(request, {token: binary}, Context(time.monotonic() + 10))
    expected = [1.0, 0.0, 0.0] * 256
    assert result['outputs']['features']['values'] == natural['vectors'][0] == expected
    dense[0, 0, 0, 0] = np.nan
    dense.tofile(binary)
    with pytest.raises(Fault, match='nonfinite'):
        worker.infer(request, {token: binary}, Context(time.monotonic() + 10))
    binary.write_bytes(b'bad')
    with pytest.raises(Fault, match='size differs'):
        worker.infer(request, {token: binary}, Context(time.monotonic() + 10))


def test_little_endian_int64_blob_enforces_exact_value_range(tmp_path):
    tensor = onnx.helper.make_tensor_value_info
    graph = onnx.helper.make_graph([onnx.helper.make_node('Identity', ['x'], ['y'])], 'identity',
        [tensor('x', onnx.TensorProto.INT64, [2])], [tensor('y', onnx.TensorProto.INT64, [2])])
    worker = make_pipeline(tmp_path, graph, 'ids', FixturePipeline, {})
    worker.context = Context(time.monotonic() + 10)
    worker.run('ids', {'x': np.asarray([0, 1], dtype=np.int64)})
    worker.model['variants'][0]['evidence']['tensor_graphs'] = certified_graphs(worker.model, worker)
    worker.qualification_shapes = None
    path, token = tmp_path / 'ids.bin', 'b_' + 'N' * 22
    request = {'task': 'tensor', 'network': 'ids', 'input': {'x': {'dtype': 'int64', 'shape': [2], 'blob_id': token}}}
    def infer(values):
        np.asarray(values, dtype='<i8').tofile(path)
        return worker.infer(request, {token: path}, Context(time.monotonic() + 10))
    allowed = [-2**53+1, 2**53-1]
    assert infer(allowed)['outputs']['y']['values'] == allowed
    for invalid in (-2**63, 2**53):
        with pytest.raises(Fault, match='exact integer'):
            infer([invalid, 1])

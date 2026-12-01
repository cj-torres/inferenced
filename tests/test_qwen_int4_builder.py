"""Compare streamed projection packing to ORT's whole-matrix CPU quantizer."""
from types import SimpleNamespace
import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
ort = pytest.importorskip('onnxruntime')
if ort.__version__ != '1.32.0':
    pytest.skip('Requires the pinned optional GenAI build runtime', allow_module_level=True)
from onnxruntime.capi._pybind_state import quantize_matmul_4bits
from hf_infget.qwen_genai_worker import StreamingProjections


@pytest.mark.parametrize('symmetric', [True, False])
def test_packed_projections_match_whole_matrix(symmetric):
    rng = np.random.default_rng(321)
    original = torch.from_numpy(rng.normal(size=(515, 96)).astype(np.float32)).to(torch.bfloat16)
    model = StreamingProjections()
    model.quant_attrs = {'matmul_block_size':32, 'bits':4, 'is_symmetric':symmetric}
    model.make_matmul_nbits = lambda layer, *args, **kwargs: layer
    actual = model.make_matmul_float(SimpleNamespace(weight=original), '/q_proj', 'activation')
    source = original.T.float().contiguous().numpy()
    packed = np.empty((515, 3, 16), np.uint8)
    scales = np.empty((515, 3), np.float32)
    zero = np.zeros((515, 2), np.uint8)
    quantize_matmul_4bits(packed, source, scales, zero, 32, 515, 96, symmetric)
    np.testing.assert_array_equal(actual.qweight, packed)
    np.testing.assert_array_equal(actual.scales, scales)
    if not symmetric:
        np.testing.assert_array_equal(actual.qzeros, zero)

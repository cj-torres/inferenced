"""Exercise the CPU graph contract without downloading document model weights."""
import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("tokenizers")
pytest.importorskip("PIL")
worker = pytest.importorskip("hf_infget.unlimited_ocr_worker")
runner = pytest.importorskip("hf_infget.unlimited_ocr_run")


def test_sparse_router_preserves_original_probabilities_and_slots(tmp_path):
    worker.decoder_graphs(tmp_path)
    route = runner.session(tmp_path / "router.onnx", 1)
    combine = runner.session(tmp_path / "combine.onnx", 1)
    x = np.zeros((2, 1280), dtype=np.float32)
    x[0, 0], x[1, 0] = 1, -1
    gate = np.zeros((64, 1280), dtype=np.float32)
    gate[:, 0] = np.arange(64) * 0.01
    scores, selected = route.run(None, {"x": x, "gate": gate})
    expected = np.exp(x @ gate.T)
    expected /= expected.sum(axis=-1, keepdims=True)
    np.testing.assert_array_equal(selected[0], np.arange(63, 57, -1))
    np.testing.assert_array_equal(selected[1], np.arange(6))
    np.testing.assert_allclose(scores, np.take_along_axis(expected, selected, axis=1), rtol=1e-6)
    routed = np.broadcast_to(selected[:, :, None], (2, 6, 1280)).astype(np.float32)
    actual = combine.run(None, {"routed": routed, "scores": scores, "residual": x, "shared": x})[0]
    np.testing.assert_allclose(actual, 2 * x + (scores[:, :, None] * routed).sum(axis=1), rtol=1e-6)


@pytest.mark.parametrize("limit", [0, 129])
def test_decode_rejects_limits_outside_qualified_cache_window(limit):
    with pytest.raises(ValueError, match="between 1 and 128"):
        runner.Reader.decode(None, None, max_tokens=limit)

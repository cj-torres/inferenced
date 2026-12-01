"""Processor contracts for the fixed-resolution SigLIP2 recipe, without model weights."""
import json
import time

import pytest

np = pytest.importorskip('numpy')
Image = pytest.importorskip('PIL.Image')
tokenizers = pytest.importorskip('tokenizers')

from system_inference.appliance.media import Context
SigLIP2Pillow = pytest.importorskip('inferenced_recipe_siglip2.pipeline').SigLIP2Pillow
from system_inference.appliance.recipes import RECIPES
from system_inference.protocol import Fault


@pytest.fixture
def processor(tmp_path):
    vocab = {'<pad>': 0, '<eos>': 1, '<unk>': 2, 'red': 3, 'green': 4}
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab=vocab, unk_token='<unk>'))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tokenizer.post_processor = tokenizers.processors.TemplateProcessing(single='$A <eos>', special_tokens=[('<eos>', 1)])
    tokenizer.enable_truncation(max_length=2)  # Package defaults must not silently truncate a request.
    tokenizer.save(str(tmp_path / 'tokenizer.json'))
    (tmp_path / 'tokenizer_config.json').write_text(json.dumps({
        'tokenizer_class': 'GemmaTokenizer', 'padding_side': 'right', 'pad_token': '<pad>',
    }))
    (tmp_path / 'preprocessor_config.json').write_text(json.dumps({
        'image_processor_type': 'SiglipImageProcessor', 'do_resize': True, 'size': {'height': 224, 'width': 224},
        'resample': 2, 'do_rescale': True, 'rescale_factor': 1/255, 'do_normalize': True,
        'image_mean': [0.5] * 3, 'image_std': [0.5] * 3,
    }))
    model = {'networks': {}, 'artifact_path': str(tmp_path), 'contract': {'settings': RECIPES['siglip2-pillow']['settings']}}
    pipeline = SigLIP2Pillow(model, {})
    pipeline.context = Context(time.monotonic() + 10)
    return pipeline


def test_siglip_pillow_tokenizer_uses_packaged_special_tokens_and_counts(processor):
    ids, count = processor.tokenize('red green')
    assert count == 3
    assert ids.dtype == np.int64
    assert ids.tolist() == [[3, 4, 1] + [0] * 61]
    assert processor.tokenize('')[0].tolist() == [[1] + [0] * 63]
    assert processor.tokenize(' '.join(['red'] * 63))[1] == 64
    with pytest.raises(Fault, match='token limit'):
        processor.tokenize(' '.join(['red'] * 64))


def test_siglip_pillow_pixels_and_alpha_compositing(processor, tmp_path):
    path = tmp_path / 'color.png'
    Image.new('RGBA', (7, 13), (255, 0, 0, 128)).save(path)
    _, arrays = processor.prepare({'parts': [{'type': 'image', 'blob_id': 'blob'}]}, {'blob': path})
    pixels = arrays['pixel_values']
    assert pixels.shape == (1, 3, 224, 224)
    assert pixels.flags.c_contiguous and pixels.dtype == np.float32
    # The shared media decoder composites onto white before RGB normalization.
    np.testing.assert_allclose(pixels[0, :, 0, 0], [1, -1/255, -1/255], atol=1e-7)
    assert processor.context.transforms[-1]['backend'] == 'pillow'
    assert arrays['input_ids'].tolist() == [[1] + [0] * 63]


def test_siglip_pillow_rejects_unknown_processor_assets(processor):
    path = processor.root / 'preprocessor_config.json'
    config = json.loads(path.read_text())
    path.write_text(json.dumps({**config, 'resample': 3}))
    with pytest.raises(Fault, match='image processor'):
        processor.load_processor()

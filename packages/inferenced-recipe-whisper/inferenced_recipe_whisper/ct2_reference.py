"""Run the immutable Faster Whisper binary directly with the original CTranslate2 runtime."""
import json
from pathlib import Path

from . import fixture_directory


def run(args):
    import ctranslate2
    import soundfile as sf
    from tokenizers import Tokenizer
    import numpy as np
    from importlib.metadata import version
    from faster_whisper.feature_extractor import FeatureExtractor
    from faster_whisper.audio import pad_or_trim
    source = Path(args.source)
    fixtures = fixture_directory(args.fixtures)
    native = ctranslate2.models.Whisper(str(source), device='cpu', compute_type='float32', inter_threads=1, intra_threads=4)
    tokenizer = Tokenizer.from_file(str(source/'tokenizer.json'))
    extractor = FeatureExtractor(feature_size=80)
    end_text = tokenizer.token_to_id('<|notimestamps|>')
    records = []
    for case in json.loads((fixtures/'whisper-cases.json').read_text()):
        samples, rate = sf.read(fixtures/case['audio'], dtype='float32')
        if rate != 16000:
            raise ValueError('Reference audio must contain 16 kHz mono samples')
        features = np.ascontiguousarray(pad_or_trim(extractor(samples)[:, :-1])[None], dtype=np.float32)
        hidden = native.encode(ctranslate2.StorageView.from_array(features))
        lang = '<|' + case['language'] + '|>' if case.get('language') else native.detect_language(hidden)[0][0][0]
        prompt = [tokenizer.token_to_id(t) for t in ('<|startoftranscript|>', lang, '<|transcribe|>')]
        if not case.get('timestamps'):
            prompt.append(end_text)
        result = native.generate(hidden, [prompt], beam_size=1, max_length=len(prompt)+256, sampling_topk=1)[0]
        tokens = result.sequences_ids[0]
        text = tokenizer.decode([i for i in tokens if i < end_text+1], skip_special_tokens=True)
        records.append({**case, 'tokens':[tokens], 'text':text, 'features':features.tolist()})
    result = {'kind':args.kind, 'cases':records, 'reference':{'ctranslate2':ctranslate2.__version__, 'faster-whisper':version('faster-whisper'), 'compute_type':'float32', 'beam_size':1}}
    Path(args.output).write_text(json.dumps(result, allow_nan=False, separators=(',',':')))

"""Offline source manifests. Origins are descriptive, never fetch instructions."""
import json
from pathlib import Path
from ..registry import hash_file
from ..protocol import Fault
CONFIG_FILES = frozenset({'config.json', 'preprocessor_config.json', 'processor_config.json', 'video_preprocessor_config.json', 'tokenizer.json',
 'tokenizer_config.json', 'special_tokens_map.json', 'generation_config.json', 'chat_template.jinja', 'chat_template.json', 'added_tokens.json', 'modules.json', '1_Pooling/config.json', 'sentence_bert_config.json',
 'config_sentence_transformers.json', 'vocab.json', 'merges.txt', 'normalizer.json', 'README.md', 'LICENSE'})


def verify_receipt(directory):
    directory = Path(directory)
    doc = json.loads((directory/'acquisition.json').read_text())
    if not isinstance(doc.get('repository'),str) or not isinstance(doc.get('revision'),str):
        raise Fault('PROFILE_MISMATCH','Invalid local source receipt')
    for file in doc['files']:
        path = directory/file['path']
        if Path(file['path']).is_absolute() or '..' in Path(file['path']).parts or path.is_symlink():
            raise Fault('PROFILE_MISMATCH', 'Invalid acquired asset path')
        if path.stat().st_size != file['size'] or hash_file(path) != file['sha256']:
            raise Fault('PROFILE_MISMATCH', 'Acquired asset was modified')
    return doc

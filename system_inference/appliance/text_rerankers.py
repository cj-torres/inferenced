"""Exact classifier layouts and assets for the CPU text-pair scoring pack."""
from ..protocol import Fault

MINILM = 'ms-marco-minilm-l6'
BGE = 'bge-reranker-v2-m3'
KINDS = (MINILM, BGE)
IDS = tuple(kind + '.v1' for kind in KINDS)
REPOSITORIES = {MINILM: 'cross-encoder/ms-marco-MiniLM-L6-v2', BGE: 'BAAI/bge-reranker-v2-m3'}
WEIGHTS = {MINILM: '821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae',
           BGE: 'd9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286'}
# SHA256 values for the classifier's published configuration and tokenizer at its reviewed revision.
PROCESSOR_HASHES = {'ms-marco-minilm-l6': {'config.json': '380e02c93f431831be65d99a4e7e5f67c133985bf2e77d9d4eba46847190bacc',
                        'special_tokens_map.json': '3c3507f36dff57bce437223db3b3081d1e2b52ec3e56ee55438193ecb2c94dd6',
                        'tokenizer.json': 'd241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66',
                        'tokenizer_config.json': 'a5c2e5a7b1a29a0702cd28c08a399b5ecc110c263009d17f7e3b415f25905fd8',
                        'vocab.txt': '07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3'},
 'bge-reranker-v2-m3': {'config.json': '13dcd6c31d9fec9d1d8e158702072f62d7fa7d312a64b9fe057bec9a08cfe41a',
                        'sentencepiece.bpe.model': 'cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865',
                        'special_tokens_map.json': '8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835',
                        'tokenizer.json': '69564b696052886ed0ac63fa393e928384e0f8caada38c1f4864a9bfbf379c15',
                        'tokenizer_config.json': '7e4c1cc848840aeccdd763458c18dd525eb0f795c992e00ebe9c28554e7db2d4'}}
_BASE = ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json')
PROCESSOR_FILES = {MINILM: (*_BASE, 'vocab.txt'), BGE: (*_BASE, 'sentencepiece.bpe.model')}
LAYOUTS = {
    MINILM: ('bert', ['BertForSequenceClassification'], 384, 6, 12, 1536, 30522, 512, 2, 0),
    BGE: ('xlm-roberta', ['XLMRobertaForSequenceClassification'], 1024, 24, 16, 4096, 250002, 8194, 1, 1),
}
_FIELDS = ('model_type', 'architectures', 'hidden_size', 'num_hidden_layers', 'num_attention_heads',
           'intermediate_size', 'vocab_size', 'max_position_embeddings', 'type_vocab_size', 'pad_token_id')


def match(config):
    layout = tuple(config.get(name) for name in _FIELDS)
    for kind, expected in LAYOUTS.items():
        if (layout == expected and 'auto_map' not in config and config.get('hidden_act') == 'gelu'
                and config.get('id2label') == {'0':'LABEL_0'} and config.get('position_embedding_type') == 'absolute'):
            return kind
    raise Fault('NEEDS_ADAPTER', 'No reviewed pairwise relevance classifier matches this source')


def check_weights(kind, sha256):
    if sha256 != WEIGHTS[kind]:
        raise Fault('NEEDS_ADAPTER', 'The classifier weights differ from the reviewed reranker checkpoint')


def check_processor(kind, digests):
    if any(digests.get(name) != expected for name, expected in PROCESSOR_HASHES[kind].items()):
        raise Fault('NEEDS_ADAPTER', 'Classifier configuration or tokenizer differs from the reviewed reranker')


def verify_source(kind, config, files):
    if (match(config) != kind or not set(PROCESSOR_FILES[kind]).issubset(files)
            or [path for path in files if path.endswith('.safetensors')] != ['model.safetensors']):
        raise Fault('NEEDS_ADAPTER', 'The acquired source differs from the reviewed classifier')
    check_processor(kind, {name: record['sha256'] for name, record in files.items()})
    check_weights(kind, files['model.safetensors']['sha256'])

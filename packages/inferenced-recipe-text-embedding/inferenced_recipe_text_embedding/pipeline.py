"""Tokenize, run the registered ONNX encoder, pool and normalize each item."""
import json

import numpy as np
from tokenizers import Tokenizer

from system_inference.appliance.pipelines import Pipeline, normalized
from system_inference.appliance.recipes import RECIPES
from system_inference.protocol import Fault


class TextEmbedding(Pipeline):
    def load_processor(self):
        kind = self.model['recipe'].removesuffix('.v1')
        if kind not in ('minilm-mean', 'bge-cls') or self.settings != RECIPES[kind]['settings']:
            raise Fault('PROFILE_MISMATCH', 'Unsupported sentence-embedding settings')
        config = json.loads((self.root / 'tokenizer_config.json').read_text())
        if (config.get('tokenizer_class') != 'BertTokenizer' or not config.get('do_lower_case')
                or config.get('padding_side', 'right') != 'right' or config.get('pad_token') != '[PAD]'):
            raise Fault('PROFILE_MISMATCH', 'Unsupported BERT tokenizer configuration')
        self.tokenizer = Tokenizer.from_file(str(self.root / 'tokenizer.json'))
        if self.tokenizer.token_to_id('[PAD]') != 0:
            raise Fault('PROFILE_MISMATCH', 'Unexpected BERT padding token')
        self.tokenizer.enable_padding(pad_id=0, pad_token='[PAD]', direction='right')
        self.tokenizer.enable_truncation(max_length=self.settings['max_input_tokens'], direction='right')

    def prepare(self, texts, purpose):
        prefix = self.settings['query_prefix'] if purpose == 'query' else ''
        encodings = self.tokenizer.encode_batch([prefix + text for text in texts])
        inputs = {
            'input_ids': np.asarray([item.ids for item in encodings], dtype=np.int64),
            'attention_mask': np.asarray([item.attention_mask for item in encodings], dtype=np.int64),
            'token_type_ids': np.asarray([item.type_ids for item in encodings], dtype=np.int64),
        }
        self.context.transforms.append({
            'type': 'tokenization', 'purpose': purpose, 'query_prefix_applied': bool(prefix),
            'max_tokens': self.settings['max_input_tokens'], 'tokens': inputs['attention_mask'].sum(axis=1).tolist(),
            'truncated': [bool(item.overflowing) for item in encodings],
        })
        return inputs

    def process(self, request, paths):
        if request['task'] != 'embedding':
            raise Fault('PROFILE_MISMATCH', 'This encoder accepts embedding requests')
        purpose = request.get('options', {}).get('purpose', 'query')
        if purpose not in ('query', 'document'):
            raise Fault('UNSUPPORTED_OPTION', 'Unknown text-embedding purpose')
        items = request['input']['items']
        if not items or any(len(item['parts']) != 1 or item['parts'][0]['type'] != 'text' for item in items):
            raise Fault('UNSUPPORTED_MODALITY', 'Each embedding item must contain one text part')
        texts = [item['parts'][0]['text'] for item in items]
        vectors = []
        # Bound peak attention memory independently of the public 32-item limit.
        for start in range(0, len(texts), 4):
            inputs = self.prepare(texts[start:start + 4], purpose)
            hidden = self.run('model', inputs)['last_hidden_state']
            if hidden.shape != (*inputs['input_ids'].shape, self.settings['dimension']):
                raise Fault('PROFILE_MISMATCH', 'Unexpected encoder output shape')
            if self.settings['pooling'] == 'cls':
                pooled = hidden[:, 0]
            else:
                mask = inputs['attention_mask'][:, :, None].astype(np.float32)
                pooled = (hidden * mask).sum(axis=1) / mask.sum(axis=1)
            vectors.extend(normalized(pooled).tolist())
        return {'task': 'embedding', 'vectors': vectors, 'dimension': self.settings['dimension']}

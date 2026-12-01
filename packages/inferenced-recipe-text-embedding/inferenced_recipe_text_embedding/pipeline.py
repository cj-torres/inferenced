"""Tokenize, run the registered ONNX encoder, pool and normalize each item."""
import json

import numpy as np
from tokenizers import Tokenizer
from tokenizers import pre_tokenizers

from system_inference.appliance.pipelines import Pipeline, normalized
from system_inference.appliance.recipes import RECIPES
from system_inference.appliance.text_encoders import KINDS, PROFILES
from system_inference.protocol import Fault


class TextEmbedding(Pipeline):
    def load_processor(self):
        kind = self.model['recipe'].removesuffix('.v1')
        if kind not in KINDS or self.settings != RECIPES[kind]['settings']:
            raise Fault('PROFILE_MISMATCH', 'Unsupported sentence-embedding settings')
        config = json.loads((self.root / 'tokenizer_config.json').read_text())
        if (kind not in PROFILES and (config.get('tokenizer_class') != 'BertTokenizer'
                or not config.get('do_lower_case') or config.get('pad_token') != '[PAD]')):
            raise Fault('PROFILE_MISMATCH', 'Unsupported BERT tokenizer configuration')
        side = self.settings.get('padding_side', 'right')
        if config.get('padding_side', side) != side:
            raise Fault('PROFILE_MISMATCH', 'Unsupported padding side')
        self.tokenizer = Tokenizer.from_file(str(self.root / 'tokenizer.json'))
        if kind in ('arctic-large-v2', 'bge-m3-dense'):
            # Transformers' XLMRobertaTokenizer loads SentencePiece's
            # precompiled character map and splits whitespace before metaspace.
            # This pinned tokenizer.json still uses the older metaspace pipeline.
            self.tokenizer.normalizer = self.tokenizer.normalizer[0]
            self.tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
                pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Metaspace(replacement='▁', prepend_scheme='always')])
        pad = config['pad_token']
        pad_id = self.tokenizer.token_to_id(pad)
        if pad_id is None or (kind not in PROFILES and pad_id != 0):
            raise Fault('PROFILE_MISMATCH', 'Unexpected encoder padding token')
        self.tokenizer.enable_padding(pad_id=pad_id, pad_token=pad, direction=side)
        self.tokenizer.enable_truncation(max_length=self.settings['max_input_tokens'], direction='right')
        self.needs_token_types = kind not in PROFILES or any(
            field.name == 'token_type_ids' for field in self.sessions['model'].session.get_inputs())
        self.hidden_output = PROFILES.get(kind, {}).get('hidden_output', 'last_hidden_state')

    def prepare(self, texts, purpose):
        prefix = self.settings['query_prefix'] if purpose == 'query' else self.settings.get('document_prefix', '')
        encodings = self.tokenizer.encode_batch([prefix + text for text in texts])
        inputs = {
            'input_ids': np.asarray([item.ids for item in encodings], dtype=np.int64),
            'attention_mask': np.asarray([item.attention_mask for item in encodings], dtype=np.int64),
        }
        if self.needs_token_types:
            inputs['token_type_ids'] = np.asarray([item.type_ids for item in encodings], dtype=np.int64)
        self.context.transforms.append({
            'type': 'tokenization', 'purpose': purpose, 'query_prefix_applied': purpose == 'query' and bool(prefix),
            'document_prefix_applied': purpose == 'document' and bool(prefix),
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
            hidden = self.run('model', inputs)[self.hidden_output]
            if hidden.shape != (*inputs['input_ids'].shape, self.settings['dimension']):
                raise Fault('PROFILE_MISMATCH', 'Unexpected encoder output shape')
            if self.settings['pooling'] == 'cls':
                pooled = hidden[:, 0]
            elif self.settings['pooling'] == 'last_token':
                # This reviewed causal encoder pads on the left; the final
                # position is the last unmasked token even for an empty string.
                pooled = hidden[:, -1]
            else:
                mask = inputs['attention_mask'][:, :, None].astype(np.float32)
                pooled = (hidden * mask).sum(axis=1) / mask.sum(axis=1)
            if self.settings['normalization'] == 'layer_norm_l2':
                # Nomic's full-dimensional Matryoshka profile applies layer
                # normalization before L2. Its scalar variance factor cancels.
                pooled = pooled - pooled.mean(axis=1, keepdims=True)
            if self.settings['normalization'] == 'none':
                if not np.isfinite(pooled).all():
                    raise Fault('WORKER_FAILED', 'Network returned nonfinite features')
            else:
                pooled = normalized(pooled)
            vectors.extend(pooled.tolist())
        return {'task': 'embedding', 'vectors': vectors, 'dimension': self.settings['dimension']}

"""Offline text-pair tokenization and unnormalized relevance logits."""
import numpy as np
from tokenizers import Tokenizer

from system_inference.appliance.pipelines import Pipeline
from system_inference.appliance.recipes import RECIPES
from system_inference.appliance.text_rerankers import BGE, KINDS
from system_inference.protocol import Fault


class TextReranker(Pipeline):
    def load_processor(self):
        self.kind = self.model['recipe'].removesuffix('.v1')
        if self.kind not in KINDS or self.settings != RECIPES[self.kind]['settings']:
            raise Fault('PROFILE_MISMATCH', 'Unsupported text reranker settings')
        self.tokenizer = Tokenizer.from_file(str(self.root / 'tokenizer.json'))
        token, pad_id = ('<pad>', 1) if self.kind == BGE else ('[PAD]', 0)
        if self.tokenizer.token_to_id(token) != pad_id:
            raise Fault('PROFILE_MISMATCH', 'Unexpected classifier tokenizer padding ID')
        self.tokenizer.enable_padding(direction='right', pad_id=pad_id, pad_token=token)
        self.tokenizer.enable_truncation(max_length=self.settings['max_pair_tokens'], direction='right', strategy='longest_first')

    def prepare(self, query, candidates):
        encoded = self.tokenizer.encode_batch([(query, text) for text in candidates])
        inputs = {'input_ids': np.asarray([row.ids for row in encoded], dtype=np.int64),
                  'attention_mask': np.asarray([row.attention_mask for row in encoded], dtype=np.int64)}
        if self.kind != BGE:
            inputs['token_type_ids'] = np.asarray([row.type_ids for row in encoded], dtype=np.int64)
        self.context.transforms.append({'type':'pair_tokenization', 'tokens':inputs['attention_mask'].sum(axis=1).tolist(),
                                        'max_tokens':self.settings['max_pair_tokens'], 'truncated':[bool(row.overflowing) for row in encoded]})
        return inputs

    def process(self, request, paths):
        if request['task'] != 'scoring':
            raise Fault('UNSUPPORTED_TASK', 'Text reranking requires a scoring request')
        query = request['input']['query']['parts'][0]['text']
        texts = [item['parts'][0]['text'] for item in request['input']['candidates']]
        scores = []
        for start in range(0, len(texts), 4):
            batch = texts[start:start + 4]
            logits = self.run('model', self.prepare(query, batch))['logits']
            if logits.shape != (len(batch), 1) or not np.isfinite(logits).all():
                raise Fault('PROFILE_MISMATCH', 'Expected one finite relevance logit per candidate')
            scores.extend(logits[:, 0].tolist())
        return {'task':'scoring', 'scores':scores, 'higher_is_better':True, 'meaning':'relevance_logit'}

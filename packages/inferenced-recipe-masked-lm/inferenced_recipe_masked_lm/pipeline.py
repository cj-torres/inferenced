"""Score single-token text replacements against the full vocabulary at one mask."""
import numpy as np
from tokenizers import Tokenizer

from system_inference.appliance.masked_lm import GENERATOR, IDS
from system_inference.appliance.pipelines import Pipeline
from system_inference.protocol import Fault


class MaskedLM(Pipeline):
    def load_processor(self):
        if self.model['recipe'] not in IDS:
            raise Fault('PROFILE_MISMATCH', 'Unknown masked language recipe')
        if self.model['recipe'] == GENERATOR + '.v1':
            from .generator_tokenizer import GeneratorTokenizer
            tokenizer = GeneratorTokenizer(self.root/'spm.model')
            self.token_ids = tokenizer.ids
            self.mask = '[MASK]'
            self.mask_id = tokenizer.mask_id
            self.special = {0,1,2,3,self.mask_id}
            return
        self.tokenizer = Tokenizer.from_file(str(self.root / 'tokenizer.json'))
        self.token_ids = lambda text: self.tokenizer.encode(text).ids
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.mask = self.settings['mask']
        self.mask_id = self.tokenizer.token_to_id(self.mask)
        self.special = {i for i, token in self.tokenizer.get_added_tokens_decoder().items() if token.special}
        if self.mask_id is None or self.tokenizer.get_vocab_size() != self.settings['vocabulary_size']:
            raise Fault('PROFILE_MISMATCH', 'Masked language tokenizer conflicts with the model')

    def prepare(self, query, candidates):
        ids = self.token_ids(query)
        if len(ids) > self.settings['max_input_tokens']:
            raise Fault('TOKEN_LIMIT', 'Masked sentence exceeds the token limit including special tokens')
        if query.count(self.mask) != 1 or ids.count(self.mask_id) != 1:
            raise Fault('UNSUPPORTED_OPTION', f'Query must contain exactly one {self.mask}')
        index = ids.index(self.mask_id)
        replacements = []
        for candidate in candidates:
            filled = self.token_ids(query.replace(self.mask, candidate, 1))
            if (len(filled) != len(ids) or filled[:index] != ids[:index] or filled[index + 1:] != ids[index + 1:]
                    or filled[index] in self.special):
                raise Fault('UNSUPPORTED_OPTION', 'Each candidate must replace the mask with one ordinary token in context')
            replacements.append(filled[index])
        return ids, index, replacements

    def distribution(self, ids, index):
        bound = self.settings['max_input_tokens']
        size = len(ids)
        feed = {
            'input_ids': np.asarray([ids + [self.settings['pad_id']] * (bound - size)], dtype=np.int64),
            'attention_mask': np.asarray([[1] * size + [0] * (bound - size)], dtype=np.int64),
            'position': np.asarray([index], dtype=np.int64),
        }
        logits = self.run('model', feed)['mask_logits']
        if logits.shape != (self.settings['vocabulary_size'],) or not np.isfinite(logits).all():
            raise Fault('PROFILE_MISMATCH', 'Invalid masked language logits')
        values = np.exp(logits.astype(np.float64) - float(np.max(logits)))
        return values / values.sum()

    def process(self, request, paths):
        if request['task'] != 'scoring':
            raise Fault('UNSUPPORTED_TASK', 'Masked language models score candidate replacements')
        inputs = request['input']
        ids, index, replacements = self.prepare(inputs['query']['parts'][0]['text'],
                                               [item['parts'][0]['text'] for item in inputs['candidates']])
        probabilities = self.distribution(ids, index)
        self.context.transforms.append({'type': 'masked_token', 'mask_position': index,
                                        'input_tokens': len(ids), 'candidate_token_ids': replacements})
        return {'task': 'scoring', 'scores': probabilities[replacements].tolist(), 'higher_is_better': True,
                'meaning': 'Conditional probability of each replacement at the mask, normalized over the full vocabulary.'}

"""Greedy decoding with a pinned tokenizer and one ONNX causal decoder."""
import numpy as np
from tokenizers import Tokenizer
from system_inference.appliance.pipelines import Pipeline
from system_inference.protocol import Fault


class CausalLM(Pipeline):
    def load_processor(self):
        self.tokenizer = Tokenizer.from_file(str(self.root / 'onnx/tokenizer.json'))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()

    def encode(self, text):
        if self.settings['prompt_format'] != 'literal':
            if '<|im_start|>' in text or '<|im_end|>' in text:
                raise Fault('UNSUPPORTED_OPTION', 'Chat turn markers are reserved')
            # Both formats follow the single-user branch of their pinned templates.
            # Qwen3 disables thinking; Qwen2.5 supplies a default system message.
            text = '<|im_start|>user\n' + text + '<|im_end|>\n<|im_start|>assistant\n'
            if self.settings['prompt_format'] == 'qwen3-single-user-nonthinking':
                text += '<think>\n\n</think>\n\n'
            else:
                text = '<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n' + text
            ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        else:
            ids = self.tokenizer.encode(text).ids
        if not ids or len(ids) >= self.settings['context_tokens']:
            raise Fault('TOKEN_LIMIT','Prompt must contain at least one token and leave room for a generated token')
        return ids

    def logits(self, ids):
        if self.model['recipe'] == 'gpt2-greedy.v1':
            values = np.asarray([ids], dtype=np.int64)
            return self.run('model', {'input_ids': values, 'attention_mask': np.ones_like(values)})['logits'][0,-1]
        padded = np.zeros((1,self.settings['context_tokens']), dtype=np.int64)
        padded[0,:len(ids)] = ids
        return self.run('model', {'input_ids': padded, 'position': np.asarray([len(ids)-1], dtype=np.int64)})['logits']

    def decode(self, text, max_new_tokens):
        prompt = self.encode(text)
        ids = list(prompt)
        result, selected_logits = [], []
        finish = 'length'
        for _ in range(min(max_new_tokens, self.settings['context_tokens'] - len(ids))):
            logits = self.logits(ids)
            if logits.ndim != 1 or not np.isfinite(logits).all():
                raise Fault('PROFILE_MISMATCH', 'Causal decoder returned invalid logits')
            ranked = logits
            penalty = self.settings.get('repetition_penalty', 1.0)
            if penalty != 1:
                ranked = logits.copy()
                seen = np.unique(ids)
                values = logits[seen]
                ranked[seen] = np.where(values < 0, values * penalty, values / penalty)
            selected = int(np.argmax(ranked))
            result.append(selected)
            selected_logits.append(float(logits[selected]))
            if selected in self.settings['eos_token_ids']:
                finish = 'stop'
                break
            ids.append(selected)
        return prompt, result, selected_logits, finish

    def process(self, request, paths):
        message, = request['input']['messages']
        text = message['parts'][0]['text']
        options = request.get('options', {})
        prompt, generated, _, finish = self.decode(text, options.get('max_new_tokens', 128))
        self.context.transforms.append({'type':'tokenization','prompt_format':self.settings['prompt_format']})
        return {'task':'generation', 'text': self.tokenizer.decode(generated, skip_special_tokens=True),
                'finish_reason':finish, 'usage':{'input_tokens':len(prompt),'output_tokens':len(generated)}}

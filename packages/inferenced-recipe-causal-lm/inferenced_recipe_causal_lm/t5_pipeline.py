"""Bounded single-source T5 generation with the two published CPU graphs."""
import numpy as np

from system_inference.protocol import Fault
from .pipeline import CausalLM


class T5(CausalLM):
    def decode(self, text, max_new_tokens):
        prompt = self.tokenizer.encode(text, add_special_tokens=True).ids
        if not 1 <= len(prompt) <= self.settings['max_input_tokens']:
            raise Fault('TOKEN_LIMIT', 'T5 source exceeds the 512-token encoder limit including EOS')
        if not 1 <= max_new_tokens <= self.settings['max_output_tokens']:
            raise Fault('TOKEN_LIMIT', 'T5 output budget exceeds the certified decoder limit')
        source = np.asarray([prompt], dtype=np.int64)
        hidden = self.run('encoder', {'input_ids':source, 'attention_mask':np.ones_like(source)})['last_hidden_state']
        sequence = [self.settings['decoder_start_token_id']]
        selected_logits = []
        finish = 'length'
        for _ in range(max_new_tokens):
            inputs = {'input_ids':np.asarray([sequence],dtype=np.int64), 'encoder_hidden_states':hidden}
            scores = self.run('decoder', inputs, ['logits'])['logits'][0,-1]
            if scores.ndim != 1 or not np.isfinite(scores).all():
                raise Fault('PROFILE_MISMATCH', 'T5 decoder returned invalid logits')
            token = int(np.argmax(scores))
            sequence.append(token)
            selected_logits.append(float(scores[token]))
            if token in self.settings['eos_token_ids']:
                finish = 'stop'
                break
        return prompt, sequence[1:], selected_logits, finish

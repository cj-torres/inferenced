# CPU text generation

Install a reviewed language model by its pinned catalog ID. The worker uses greedy decoding on a CPU ONNX graph and reports the number of input and output tokens and the reason decoding stopped.

```sh
hf-infget install openai-community/gpt2
inference generate gpt2-greedy --text 'The capital of France is' --max-new-tokens 12 --device cpu --json
```

GPT-2 and OPT accept one text-only user message as a literal completion prompt. The recipe has a 128-token combined context limit including generated tokens. A request stops at the first end-of-sequence token, at the requested output length, or at the context limit. The tokenized prompt must contain at least one token and leave room for one new token. Only greedy decoding (temperature zero) is supported.

Qwen3-0.6B formats its single user message with the upstream chat template in non-thinking mode. Qwen2.5-1.5B-Instruct uses its published default system message and repetition penalty. The receipt records the prompt format.

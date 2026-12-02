# Qwen3.8-27B on CPU

This build uses the Qwen3.8-27B checkpoint and AMD’s pinned ONNX CPU conversion. The bundle contains a 4-bit language decoder, an FP32 token embedding table and an FP32 vision encoder. Downloads total 22.6 GB. Allow space for the Hub cache, build workspace and finished bundle.

From a release checkout, install the downloader and its GenAI dependencies into a dedicated environment. ONNX and tokenizers are also required during the build.

```bash
python3 -m venv .venv-qwen38
.venv-qwen38/bin/pip install ./packages/inference-client './packages/hf-infget[genai]' \
  'onnx==1.19.0' 'tokenizers==0.22.2'
.venv-qwen38/bin/hf-infget build-onnx Qwen/Qwen3.8-27B \
  --python "$PWD/.venv-qwen38/bin/python" --output "$PWD/qwen38-27b"
```

The builder checks the 248,077-entry vocabulary and compares all 30,720 values in six normalization tensors at transformer layers 0, 31 and 63 with values derived from the original BF16 checkpoint. It standardizes the decoder's RMS normalization nodes and checks the resulting graphs with ONNX Runtime on CPU. These comparisons cover the sampled tensors. Full native BF16 logit parity remains unmeasured. [Source checkpoint](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) · [AMD conversion](https://huggingface.co/amd/Qwen3.8-27B-fp32-ve-fp32-int4-k_quant-gs128-text-cpu-onnx/tree/d917eb41ddfa453fd0a0ce570eda3591bf7d926f)

## Generate text or answer an image question

The text command uses the checkpoint's published chat template with thinking disabled and greedy decoding. The following prompt returned exactly `42` on the tested CPU.

```bash
.venv-qwen38/bin/hf-infget-genai "$PWD/qwen38-27b" \
  --no-thinking --max-new-tokens 8 --prompt 'What is 17 plus 25? Answer with only the number.'
```

For a single PNG, use the image entry point. Each side must be 32–512 pixels. The image command accepts up to 64 output tokens.

```bash
.venv-qwen38/bin/python -m hf_infget.qwen_vl_int4 "$PWD/qwen38-27b" \
  --image square.png --prompt 'What color fills the image? Answer with one word.' \
  --max-new-tokens 6
```

The public build checked red and blue squares and returned `red` and `Blue`. It took 4 minutes 32 seconds and peaked at 25.6 GiB of host RAM under a 26 GiB limit and zero swap. A cold standalone process answered the arithmetic prompt in 44 seconds on the Ryzen 7 2700X. These are CPU results. The release exposes this model through the standalone commands above.

## Reproduce a read-only tool-selection test

The model received two LOA function descriptions and a request to read `release.txt` in the named location `plans`. It selected `loa_files_read` and returned both arguments in the checkpoint’s tool-call format. The harness recorded the proposed call and made zero MCP requests. This single case tested tool selection and argument formatting. The cold process took about three minutes on the same CPU.

Run the following example from the directory containing the built bundle. Its only model output is text.

```python
import json
from pathlib import Path
import onnxruntime_genai as og

bundle = Path("qwen38-27b")
model = og.Model(str(bundle))
tokenizer = og.Tokenizer(model)
properties = {"location": {"type": "string"}, "paths": {"type": "array", "items": {"type": "string"}}}
parameters = {"type": "object", "properties": properties,
              "required": ["location", "paths"], "additionalProperties": False}
tools = [
    {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}
    for name, description in (
        ("loa_files_read", "Read text files inside a named location."),
        ("loa_files_stat", "Look up file size and timestamps in a named location."),
    )
]
messages = [{"role": "user", "content": "Use the appropriate tool to read the contents of release.txt in the named location plans."}]
template = "{%- set enable_thinking = false -%}" + (bundle / "chat_template.jinja").read_text()
prompt = tokenizer.apply_chat_template(json.dumps(messages), template_str=template, tools=json.dumps(tools))
inputs = tokenizer.encode(prompt)
params = og.GeneratorParams(model)
params.set_search_options(do_sample=False, max_length=len(inputs) + 96)
generator = og.Generator(model, params)
generator.append_tokens(inputs)
while not generator.is_done():
    generator.generate_next_token()
print(tokenizer.decode(generator.get_sequence(0)[len(inputs):]))
```

The recorded call corresponds to `loa_files_read({"location":"plans","paths":["release.txt"]})`.

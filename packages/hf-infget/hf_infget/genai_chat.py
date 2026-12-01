"""Run a locally built ONNX Runtime GenAI artifact with its published chat template."""
import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path, help='Directory emitted by hf-infget build-onnx')
    parser.add_argument('--prompt', required=True)
    parser.add_argument('--max-new-tokens', type=int, default=64)
    parser.add_argument('--no-thinking', action='store_true', help='Use the checkpoint’s non-thinking chat option when supported')
    args = parser.parse_args(argv)
    if args.max_new_tokens < 1:
        parser.error('--max-new-tokens must be positive')
    try:
        import onnxruntime_genai as og
    except ModuleNotFoundError:
        parser.error('Install hf-infget[genai] in the generation environment')
    config = json.loads((args.model/'genai_config.json').read_text())
    model = og.Model(str(args.model))
    tokenizer = og.Tokenizer(model)
    template = None
    if args.no_thinking:
        template = '{%- set enable_thinking = false -%}' + (args.model/'chat_template.jinja').read_text()
    prompt = tokenizer.apply_chat_template(json.dumps([{'role':'user','content':args.prompt}]), template_str=template)
    inputs = tokenizer.encode(prompt)
    length = len(inputs) + args.max_new_tokens
    if length > config['model']['context_length']:
        parser.error('The prompt and requested output exceed this checkpoint’s context length')
    params = og.GeneratorParams(model)
    params.set_search_options(do_sample=False, max_length=length)
    generator = og.Generator(model, params)
    generator.append_tokens(inputs)
    while not generator.is_done():
        generator.generate_next_token()
    print(tokenizer.decode(generator.get_sequence(0)[len(inputs):]))


if __name__ == '__main__':
    main()

"""Produce greedy captions with independent native generation and RGB preprocessing."""
import json
from pathlib import Path
from .cases import cases
from .source import load

PROMPT = 'What does the image describe?'


def evaluate(model, source, *, official_processor=False):
    import torch
    from transformers import CLIPImageProcessor, PreTrainedTokenizerFast

    image_processor = CLIPImageProcessor.from_pretrained(source, local_files_only=True)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(source, local_files_only=True)
    ids = tokenizer(PROMPT, return_tensors='pt').input_ids
    rows = []
    for name, image in cases():
        pixels = image_processor(images=image, return_tensors='pt').pixel_values
        with torch.inference_mode():
            if official_processor:
                prefix = torch.full((1,577),model.config.image_token_id, dtype=torch.long)
                encoded = {'input_ids':torch.cat([prefix, ids], dim=1), 'pixel_values':pixels}
            else:
                from transformers.modeling_outputs import BaseModelOutput
                vision = model.get_image_features(pixels).pooler_output
                merged = torch.cat([vision, model.get_input_embeddings()(ids)], dim=1)
                hidden = model.model.language_model.encoder(inputs_embeds=merged).last_hidden_state
                encoded = {'encoder_outputs':BaseModelOutput(last_hidden_state=hidden)}
            result = model.generate(**encoded, decoder_start_token_id=2, eos_token_id=2, pad_token_id=1,
                                    do_sample=False, num_beams=1, no_repeat_ngram_size=3, max_new_tokens=48,
                                    forced_bos_token_id=0, forced_eos_token_id=None, return_dict_in_generate=True,
                                    output_logits=True, use_cache=False)
        tokens = result.sequences[0,1:].tolist()
        rows.append({'name': name, 'prompt_ids':ids[0].tolist(), 'tokens':tokens,
                     'text':tokenizer.decode(tokens, skip_special_tokens=True),
                     'logits':[float(step[0,tok]) for step,tok in zip(result.logits,tokens,strict=True)],
                     'pixels':pixels[0,:,::85,::79].tolist()})
    return rows


def run(args):
    import torch, transformers
    torch.set_num_threads(2)
    source = Path(args.source)
    model = load(source)
    rows = evaluate(model,source)
    oracle = json.loads(Path(__file__).with_name('baseline.json').read_text())
    for actual, expected in zip(rows, oracle['cases'], strict=True):
        if (actual['name'] != expected['name'] or actual['tokens'] != expected['tokens']
                or actual['text'] != expected['text']
                or max(abs(x-y) for x,y in zip(actual['logits'], expected['logits'], strict=True)) > .02):
            raise ValueError('Original Florence checkpoint differs from the independent upstream caption baseline')
    Path(args.output).write_text(json.dumps({'kind':args.kind, 'cases':rows, 'reference':{
        'engine':'transformers.Florence2ForConditionalGeneration.generate', 'torch':torch.__version__,
        'transformers':transformers.__version__,
    }},allow_nan=False))

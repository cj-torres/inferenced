"""Reference generation via the original model, native tokenizer and upstream template."""
import json
from pathlib import Path
from .cases import CASES, T5_CASES
from .export import load_model
from system_inference.appliance.causal_lm import T5, check_files
from system_inference.appliance.source_receipt import verify_receipt


def run(args):
    import torch
    import transformers
    from transformers import AutoTokenizer

    torch.set_num_threads(2)
    source = verify_receipt(args.source)
    check_files(args.kind, {row['path']: row['sha256'] for row in source['files']})
    if args.kind == T5:
        from transformers import AutoModelForSeq2SeqLM
        model = AutoModelForSeq2SeqLM.from_pretrained(args.source, dtype=torch.float32, local_files_only=True,
                                                       use_safetensors=True, trust_remote_code=False).eval()
    else:
        model = load_model(args.source, args.kind)
    tokenizer = AutoTokenizer.from_pretrained(args.source, local_files_only=True, trust_remote_code=False)
    cases = []
    for text, count in (T5_CASES if args.kind == T5 else CASES):
        if args.kind.startswith(('qwen3-', 'qwen2.5-')):
            ids = tokenizer.apply_chat_template([{'role':'user','content':text}], tokenize=True, return_dict=True,
                                                add_generation_prompt=True, enable_thinking=False)['input_ids']
        else:
            ids = tokenizer(text)['input_ids']
        enc = torch.tensor([ids])
        with torch.inference_mode():
            output = model.generate(input_ids=enc, attention_mask=torch.ones_like(enc), do_sample=False,
                                    max_new_tokens=count, return_dict_in_generate=True, output_logits=True)
        prefix_length = 1 if args.kind == T5 else len(ids)
        new = output.sequences[0, prefix_length:].tolist()
        selected = [float(logits[0,i]) for logits,i in zip(output.logits, new, strict=True)]
        cases.append({'prompt_ids':ids, 'tokens':new, 'text':tokenizer.decode(new, skip_special_tokens=True),
                      'selected_logits':selected})
    Path(args.output).write_text(json.dumps({'kind':args.kind, 'cases':cases,
        'reference':{'engine':'transformers.generate','torch':torch.__version__,'transformers':transformers.__version__}},
        allow_nan=False))

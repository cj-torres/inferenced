"""Reconstruct Microsoft's enhanced mask decoder from the six-layer generator state."""
import json
from importlib.resources import files
from pathlib import Path

import torch
from transformers import DebertaV2Config
from transformers.models.deberta_v2.modeling_deberta_v2 import DebertaV2Model, DebertaV2OnlyMLMHead

from system_inference.appliance.masked_lm import GENERATOR, GENERATOR_WEIGHT, check_files
from system_inference.appliance.source_receipt import verify_receipt
from .cases import cases
from .generator_tokenizer import GeneratorTokenizer


class Generator(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.deberta = DebertaV2Model(config)
        self.deberta.embeddings.position_embeddings = torch.nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.lm_predictions = DebertaV2OnlyMLMHead(config)

    def forward(self, input_ids, attention_mask, position):
        encoder = self.deberta.encoder
        states = self.deberta(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True).hidden_states
        # The published generator keeps position embeddings out of the initial
        # representation. Its mask head refines the penultimate state with the
        # final attention layer twice, sharing that layer's trained weights.
        hidden = states[-2]
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)[None, :]
        query = hidden + self.deberta.embeddings.position_embeddings(positions)
        mask = encoder.get_attention_mask(attention_mask)
        relative = encoder.get_rel_pos(hidden)
        embeddings = encoder.get_rel_embedding()
        for _ in range(2):
            query = encoder.layer[-1](hidden, mask, query_states=query, relative_pos=relative, rel_embeddings=embeddings)[0]
        selected = torch.index_select(query, 1, position)
        return self.lm_predictions(selected, self.deberta.embeddings.word_embeddings)[0, 0]


def load_generator(source):
    receipt = verify_receipt(source)
    check_files(GENERATOR, {f['path']: f['sha256'] for f in receipt['files']})
    config = DebertaV2Config.from_json_file(str(source/'generator_config.json'))
    config.legacy = False
    model = Generator(config)
    state = torch.load(source/GENERATOR_WEIGHT, map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval()


def reference(args):
    torch.set_num_threads(2)
    source = Path(args.source)
    generator = load_generator(source)
    tokenizer = GeneratorTokenizer(source/'spm.model')
    oracle = json.loads(files(__package__).joinpath('fixtures/mdeberta-generator.json').read_text())
    rows = []
    for (query, candidates), expected in zip(cases('[MASK]'), oracle['cases'], strict=True):
        ids = tokenizer.ids(query)
        index = ids.index(tokenizer.mask_id)
        replacements = [tokenizer.ids(query.replace('[MASK]', text))[index] for text in candidates]
        values = torch.tensor([ids])
        with torch.inference_mode():
            scores = generator(values, torch.ones_like(values), torch.tensor([index])).double().softmax(-1)
        top = scores.topk(5).indices.tolist()
        if (ids != expected['ids'] or replacements != expected['candidate_ids'] or top != expected['top']
                or max(abs(float(scores[i])-value) for i,value in zip(top+replacements,
                       expected['probabilities']+expected['scores'], strict=True)) > 0.0001):
            raise ValueError('Masked generator differs from the original Microsoft reference implementation')
        rows.append({'input_ids':ids,'index':index,'candidate_ids':replacements,'scores':scores[replacements].tolist(),
                     'top_ids':top,'top_scores':scores[top].tolist()})
    Path(args.output).write_text(json.dumps({'kind':GENERATOR,'cases':rows,'reference':{
        'engine':'microsoft/DeBERTa enhanced mask decoder','commit':oracle['commit'],'torch':torch.__version__}},allow_nan=False))

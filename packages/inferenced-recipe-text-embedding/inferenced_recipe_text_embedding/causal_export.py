"""Export the Qwen3 embedding backbone with causal attention and dynamic padding."""


def export(model, folder):
    import torch
    from system_inference.appliance.onnx_export import export_with_weights

    class Backbone(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask):
            positions = torch.arange(input_ids.shape[1], device=input_ids.device)[None, :]
            causal = positions[:, :, None] >= positions[:, None, :]
            allowed = causal[:, None] & attention_mask[:, None, None, :].bool()
            additive = (~allowed).float() * torch.finfo(torch.float32).min
            return self.model(input_ids=input_ids, attention_mask=additive, position_ids=positions,
                              use_cache=False, return_dict=False)[0]

    ids = torch.tensor([[12, 61, 151643], [151643, 98, 151643]])
    mask = torch.tensor([[1, 1, 1], [0, 1, 1]])
    axes = {key: {0: 'batch', 1: 'sequence'} for key in ('input_ids', 'attention_mask', 'last_hidden_state')}
    export_with_weights(Backbone(model).eval(), (ids, mask), ['input_ids', 'attention_mask'],
                        'last_hidden_state', folder, dynamic_axes=axes)

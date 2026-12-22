"""Hold input and loss fixed while changing trainable weights."""
from torch import nn
IDS = ['frozen','last','rank8','rank32','wide','nf4','last3','last4','last5','last6','attention','ffn']


class Update(nn.Module):
    def __init__(self, layer, rank):
        super().__init__()
        self.layer = layer
        self.down = nn.Linear(layer.in_features, rank, bias=False)
        self.up = nn.Linear(rank, layer.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.layer(x)+2*self.up(self.down(x))


def quantize(model):
    import bitsandbytes as bnb
    import torch
    # Replace the 6 dense projections of each BERT block before adding adapters.
    targets = [(m,k,layer) for m in model.encoder.modules()
               for k,layer in m.named_children() if isinstance(layer,nn.Linear)]
    assert len(targets)==6*len(model.encoder.layer)
    for parent,key,layer in targets:
        q = bnb.nn.Linear4bit(layer.in_features,layer.out_features,
            bias=layer.bias is not None,compute_dtype=torch.float16,quant_type="nf4",
            compress_statistics=True)
        q.load_state_dict(layer.state_dict())
        setattr(parent,key,q.requires_grad_(False))


def adapt(model, variant):
    model.requires_grad_(False)
    if variant.startswith('last'):
        depth = int(variant[4:] or 1)
        for block in model.encoder.layer[-depth:]:
            block.requires_grad_(True)
    elif variant in ('attention','ffn'):
        for block in model.encoder.layer:
            if variant == 'attention':
                block.attention.requires_grad_(True)
            else:
                block.intermediate.requires_grad_(True)
                block.output.requires_grad_(True)
    elif variant != 'frozen':
        if variant == 'nf4':
            import torch
            # Quantizer construction initializes temporary weights. Preserve the
            # random stream for matched adapter initialization and dropout.
            with torch.random.fork_rng(devices=[]):
                quantize(model)
        rank = 32 if variant=='rank32' else 8
        for block in model.encoder.layer:
            attn = block.attention.self
            attn.query = Update(attn.query,rank)
            attn.value = Update(attn.value,rank)
            if variant == 'wide':
                attn.key = Update(attn.key,rank)
                block.attention.output.dense = Update(block.attention.output.dense,rank)


def lr(variant):
    return 3e-5 if variant.startswith('last') or variant in ('frozen','attention','ffn') else 3e-4

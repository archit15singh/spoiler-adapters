"""Hold input and loss fixed while changing trainable weights."""
from torch import nn
IDS = ['frozen','last','rank8']


class Update(nn.Module):
    def __init__(self, layer, rank):
        super().__init__()
        self.layer = layer
        self.down = nn.Linear(layer.in_features, rank, bias=False)
        self.up = nn.Linear(rank, layer.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.layer(x)+2*self.up(self.down(x))


def adapt(model, variant):
    model.requires_grad_(False)
    if variant == 'last':
        model.encoder.layer[-1].requires_grad_(True)
    elif variant == 'rank8':
        for block in model.encoder.layer:
            attn = block.attention.self
            attn.query = Update(attn.query,8)
            attn.value = Update(attn.value,8)


def lr(variant):
    return 3e-4 if variant == 'rank8' else 3e-5

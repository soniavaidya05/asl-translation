from typing import Any

import torch
import torch.nn as nn

class ChannelEmbedding(nn.Module):
    """Camgoz et al. (2020) eq. 3 without PosEnc: Softsign(BatchNorm(xW + b))"""
    def __init__(self, in_dim: int, embed_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, embed_dim)
        self.norm = nn.BatchNorm1d(embed_dim)
        self.activation = nn.Softsign()

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor=None) -> torch.Tensor:
        x = self.linear(x)
        if pad_mask is None:
            x = self.norm(x.reshape(-1, x.size(-1))).reshape(x.shape)
        else:
            valid = ~pad_mask
            out = torch.zeros_like(x)
            out[valid] = self.norm(x[valid])
            x = out
        return self.activation(x)

class MultiStreamEmbedding(nn.Module):
    def __init__(self, in_dim: dict, embed_dim: int=128):
        super().__init__()
        self.streams = nn.ModuleDict({k: ChannelEmbedding(d, embed_dim) for k, d in in_dim.items()})

    def forward(self, inputs: dict, pad_mask: torch.Tensor=None) -> dict[str, Any]:
        outputs = {}
        for name in self.streams:
            layer = self.streams[name]
            outputs[name] = layer(inputs[name], pad_mask)
        return outputs
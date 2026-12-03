"""Small variable-length examples."""

import torch
from torch import Tensor

from .model import ModelConfig


def make_synthetic_batch(config: ModelConfig, device: str = "cpu"
                         ) -> tuple[Tensor, Tensor, Tensor]:
    if config.pad_id != 0 or config.vocab_size < 4 or config.max_len < 12:
        raise ValueError("Synthetic demo needs pad_id=0, vocab_size>=4, max_len>=12")
    frame_lengths = torch.tensor([12, 8], device=device)
    frames = torch.randn(2, 12, config.d_model, device=device)
    padding_mask = torch.arange(12, device=device)[None, :] >= frame_lengths[:, None]
    frames = frames.masked_fill(padding_mask.unsqueeze(-1), 0)
    tokens = torch.zeros(2, 8, dtype=torch.long, device=device)
    for row, length in enumerate((8, 5)):
        tokens[row, 0] = 1
        tokens[row, 1:length - 1] = torch.randint(3, config.vocab_size, (length - 2,),
                                                 device=device)
        tokens[row, length - 1] = 2
    return frames, tokens, padding_mask

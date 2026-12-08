"""Batch-first encoder/decoder modules; feature extraction and fusion live upstream."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class ModelConfig:
    d_model: int = 32
    nhead: int = 4
    encoder_layers: int = 1
    decoder_layers: int = 1
    dim_feedforward: int = 64
    dropout: float = 0.0
    vocab_size: int = 32
    pad_id: int = 0
    max_len: int = 128

    def __post_init__(self):
        for name in ("d_model", "nhead", "encoder_layers", "decoder_layers",
                     "dim_feedforward", "vocab_size", "max_len"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.d_model % self.nhead:
            raise ValueError("d_model must be divisible by nhead")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if not 0 <= self.pad_id < self.vocab_size:
            raise ValueError("pad_id must be a valid vocabulary index")


class PositionalEncoding(nn.Module):
    """Add fixed temporal position vectors to embeddings shaped [B, T, D]."""

    def __init__(self, d_model: int, max_len: int = 128):
        super().__init__()
        if d_model <= 0 or max_len <= 0:
            raise ValueError("d_model and max_len must be positive")
        positions = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        frequencies = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        encoding = torch.zeros(max_len, d_model)
        encoding[:, 0::2] = torch.sin(positions * frequencies)
        # Slicing also supports an odd embedding width.
        encoding[:, 1::2] = torch.cos(positions * frequencies[:d_model // 2])
        self.register_buffer("encoding", encoding.unsqueeze(0), persistent=False)

    def forward(self, embeddings: Tensor) -> Tensor:
        if embeddings.ndim != 3 or embeddings.size(-1) != self.encoding.size(-1):
            raise ValueError("Expected embeddings shaped [batch, sequence, d_model]")
        if not 0 < embeddings.size(1) <= self.encoding.size(1):
            raise ValueError("Sequence length must be between 1 and max_len")
        return embeddings + self.encoding[:, :embeddings.size(1)].to(embeddings.dtype)


def _check_padding_mask(mask: Tensor | None, values: Tensor, name: str) -> None:
    if mask is None:
        return
    if mask.dtype != torch.bool or mask.shape != values.shape[:2]:
        raise ValueError(f"{name} must be boolean with shape [batch, sequence]")
    if mask.all(dim=1).any():
        raise ValueError(f"{name} cannot mask every position of a sequence")


class SignEncoder(nn.Module):
    """Encode one channel's frame embeddings; True in the mask means padding."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.position = PositionalEncoding(config.d_model, config.max_len)
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model, nhead=config.nhead,
            dim_feedforward=config.dim_feedforward, dropout=config.dropout,
            batch_first=True,
        )
        self.layers = nn.TransformerEncoder(
            layer, num_layers=config.encoder_layers, enable_nested_tensor=False,
        )
        _initialize_matrices(self)

    def forward(self, frames: Tensor, padding_mask: Tensor | None = None) -> Tensor:
        _check_padding_mask(padding_mask, frames, "padding_mask")
        return self.layers(self.position(frames), src_key_padding_mask=padding_mask)


class TextDecoder(nn.Module):
    """Decode arbitrary encoder/fusion memory into unnormalized vocabulary logits."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model,
                                      padding_idx=config.pad_id)
        self.position = PositionalEncoding(config.d_model, config.max_len)
        layer = nn.TransformerDecoderLayer(
            d_model=config.d_model, nhead=config.nhead,
            dim_feedforward=config.dim_feedforward, dropout=config.dropout,
            batch_first=True,
        )
        self.layers = nn.TransformerDecoder(layer, num_layers=config.decoder_layers)
        self.output = nn.Linear(config.d_model, config.vocab_size)
        _initialize_matrices(self)
        with torch.no_grad():
            self.embedding.weight[config.pad_id].zero_()

    def forward(self, tokens: Tensor, memory: Tensor,
                memory_padding_mask: Tensor | None = None) -> Tensor:
        if tokens.ndim != 2 or tokens.size(1) == 0:
            raise ValueError("tokens must have shape [batch, nonempty text_length]")
        if (memory.ndim != 3 or memory.size(0) != tokens.size(0)
                or memory.size(2) != self.config.d_model or memory.size(1) == 0):
            raise ValueError("memory must have shape [batch, nonempty memory_length, d_model]")
        text_padding_mask = tokens.eq(self.config.pad_id)
        _check_padding_mask(memory_padding_mask, memory, "memory_padding_mask")
        _check_padding_mask(text_padding_mask, tokens, "text_padding_mask")
        # Right-padded sequences beginning with BOS ensure every query has a valid key.
        if text_padding_mask[:, 0].any():
            raise ValueError("Text must begin with a non-padding token (normally BOS)")
        causal_mask = torch.ones(tokens.size(1), tokens.size(1), dtype=torch.bool,
                                 device=tokens.device).triu(diagonal=1)
        embedded = self.position(self.embedding(tokens) * math.sqrt(self.config.d_model))
        decoded = self.layers(
            embedded, memory, tgt_mask=causal_mask,
            tgt_key_padding_mask=text_padding_mask,
            memory_key_padding_mask=memory_padding_mask,
        )
        return self.output(decoded)


class SignToTextModel(nn.Module):
    """Single-channel scaffold. Fusion models can call decoder(memory=...) directly."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.encoder = SignEncoder(config)
        self.decoder = TextDecoder(config)

    def forward(self, frames: Tensor, decoder_tokens: Tensor,
                frame_padding_mask: Tensor | None = None) -> Tensor:
        memory = self.encoder(frames, frame_padding_mask)
        return self.decoder(decoder_tokens, memory, frame_padding_mask)


def _initialize_matrices(module: nn.Module) -> None:
    # PyTorch clones layers with identical initial values. Initialize matrices
    # independently so deeper stacks (and separate channel instances) differ.
    for parameter in module.parameters():
        if parameter.ndim > 1:
            nn.init.xavier_uniform_(parameter)

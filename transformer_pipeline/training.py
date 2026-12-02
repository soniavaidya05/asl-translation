"""Teacher forcing, one optimizer step, and training checkpoints."""

from dataclasses import asdict
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .model import ModelConfig, SignToTextModel


def teacher_forcing_tokens(tokens: Tensor) -> tuple[Tensor, Tensor]:
    """Split [BOS, ..., EOS, PAD, ...] into previous-token inputs and next-token targets."""
    if tokens.ndim != 2 or tokens.size(1) < 2:
        raise ValueError("Expected [batch, text_length >= 2] token IDs")
    return tokens[:, :-1], tokens[:, 1:]


def token_loss(logits: Tensor, targets: Tensor, pad_id: int) -> Tensor:
    if logits.ndim != 3 or logits.shape[:2] != targets.shape:
        raise ValueError("Expected logits [B, L, V] and targets [B, L]")
    if not targets.ne(pad_id).any():
        raise ValueError("At least one non-padding target is required")
    # Cross entropy consumes raw logits; do not apply softmax beforehand.
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
                           ignore_index=pad_id)


def check_gradients(model: nn.Module) -> float:
    """Require every trainable parameter to participate, with finite gradients."""
    squared_norm = 0.0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.grad is None:
            raise RuntimeError(f"Missing gradient: {name}")
        if not torch.isfinite(parameter.grad).all():
            raise RuntimeError(f"Non-finite gradient: {name}")
        squared_norm += parameter.grad.detach().float().square().sum().item()
    if squared_norm == 0:
        raise RuntimeError("All parameter gradients are zero")
    return squared_norm ** 0.5


def train_step(model: SignToTextModel, optimizer: torch.optim.Optimizer,
               frames: Tensor, tokens: Tensor, frame_padding_mask: Tensor | None = None,
               max_grad_norm: float = 1.0) -> dict[str, float]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    decoder_tokens, targets = teacher_forcing_tokens(tokens)
    logits = model(frames, decoder_tokens, frame_padding_mask)
    loss = token_loss(logits, targets, model.config.pad_id)
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite loss")
    loss.backward()
    grad_norm = check_gradients(model)
    nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=True)
    optimizer.step()
    return {"loss": loss.detach().item(), "grad_norm": grad_norm}


def save_checkpoint(path: str | Path, model: SignToTextModel,
                    optimizer: torch.optim.Adam, step: int) -> None:
    """Save this scaffold's model and Adam state; no data or tokenizer is bundled."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format_version": 1, "config": asdict(model.config),
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "step": step}, path)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu"
                    ) -> tuple[SignToTextModel, torch.optim.Adam, int]:
    state = torch.load(path, map_location=device, weights_only=True)
    if state["format_version"] != 1:
        raise ValueError("Unsupported checkpoint format")
    model = SignToTextModel(ModelConfig(**state["config"])).to(device)
    model.load_state_dict(state["model"])
    optimizer = torch.optim.Adam(model.parameters())
    optimizer.load_state_dict(state["optimizer"])
    return model, optimizer, state["step"]

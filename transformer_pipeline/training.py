"""Training, validation, and checkpoints for all fusion strategies."""

from dataclasses import asdict
from pathlib import Path
import time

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


def move_batch(batch: dict, device: str | torch.device) -> dict:
    return {name: value.to(device) if isinstance(value, Tensor) else value
            for name, value in batch.items()}


def train_step(model: SignToTextModel, optimizer: torch.optim.Optimizer,
               batch: dict, max_grad_norm: float = 1.0) -> dict[str, float]:
    batch = move_batch(batch, next(model.parameters()).device)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    decoder_tokens, targets = teacher_forcing_tokens(batch["tokens"])
    logits = model(batch, decoder_tokens)
    loss = token_loss(logits, targets, model.config.pad_id)
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite loss")
    loss.backward()
    grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm,
                                       error_if_nonfinite=True)
    optimizer.step()
    return {"loss": loss.detach().item(), "grad_norm": grad_norm.item()}


def run_epoch(model: SignToTextModel, loader, optimizer=None) -> dict:
    model.train(optimizer is not None)
    total_loss, total_tokens, steps = 0.0, 0, 0
    for batch in loader:
        count = batch["tokens"][:, 1:].ne(model.config.pad_id).sum().item()
        if optimizer is not None:
            loss = train_step(model, optimizer, batch)["loss"]
        else:
            batch = move_batch(batch, next(model.parameters()).device)
            inputs, targets = teacher_forcing_tokens(batch["tokens"])
            with torch.no_grad():
                loss = token_loss(model(batch, inputs), targets, model.config.pad_id)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite validation loss")
                loss = loss.item()
        # Weight batches by real target tokens, not padded sequence length.
        total_loss += loss * count
        total_tokens += count
        steps += 1
    if total_tokens == 0:
        raise ValueError("The loader contains no target tokens")
    return {"loss": total_loss / total_tokens, "steps": steps}


def save_checkpoint(path: str | Path, model: SignToTextModel,
                    optimizer: torch.optim.Adam, vocab: list[str],
                    epoch: int, step: int, history: list[dict]) -> None:
    if len(vocab) != model.config.vocab_size:
        raise ValueError("Vocabulary size does not match the model")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format_version": 2, "config": asdict(model.config),
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "vocab": vocab, "epoch": epoch, "step": step, "history": history}, path)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu"
                    ) -> tuple[SignToTextModel, torch.optim.Adam, dict]:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format_version") != 2:
        raise ValueError("This checkpoint predates the three-strategy model")
    model = SignToTextModel(ModelConfig(**state["config"])).to(device)
    model.load_state_dict(state["model"])
    optimizer = torch.optim.Adam(model.parameters())
    optimizer.load_state_dict(state["optimizer"])
    return model, optimizer, state


def fit(model: SignToTextModel, optimizer: torch.optim.Adam, train_loader,
        val_loader, vocab: list[str], epochs: int, output_dir: str | Path,
        state: dict | None = None) -> list[dict]:
    output_dir = Path(output_dir)
    if state is None and (output_dir / "latest.pt").exists():
        raise ValueError("This run already exists; resume it or choose a new output directory")
    history = list(state["history"]) if state else []
    start_epoch = state["epoch"] if state else 0
    step = state["step"] if state else 0
    best_loss = min((row["val_loss"] for row in history), default=float("inf"))
    for epoch in range(start_epoch + 1, epochs + 1):
        start = time.perf_counter()
        train = run_epoch(model, train_loader, optimizer)
        val = run_epoch(model, val_loader)
        step += train["steps"]
        row = {"epoch": epoch, "train_loss": train["loss"], "val_loss": val["loss"],
               "seconds": time.perf_counter() - start}
        history.append(row)
        save_checkpoint(output_dir / "latest.pt", model, optimizer, vocab, epoch, step, history)
        if val["loss"] < best_loss:
            best_loss = val["loss"]
            save_checkpoint(output_dir / "best.pt", model, optimizer, vocab, epoch, step, history)
        print(f"Epoch {epoch}: train={train['loss']:.4f}, val={val['loss']:.4f}, "
              f"time={row['seconds']:.1f}s")
    return history

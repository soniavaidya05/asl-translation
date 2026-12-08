"""
Test the basic transformer with mock tensors from synthetic.py.
Run with: python3 -m transformer_pipeline.demo
"""

import argparse
from pathlib import Path

import torch

from .model import ModelConfig, SignToTextModel
from .synthetic import make_synthetic_batch
from .training import (check_gradients, load_checkpoint, save_checkpoint,
                       teacher_forcing_tokens, token_loss, train_step)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(__file__).parent / "artifacts" / "synthetic.pt")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    config = ModelConfig()
    model = SignToTextModel(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    frames, tokens, padding_mask = make_synthetic_batch(config)
    decoder_tokens, targets = teacher_forcing_tokens(tokens)

    # This leaf tensor lets us explicitly check gradients reaching frame embeddings.
    gradient_input = frames.clone().requires_grad_()
    positioned = model.encoder.position(gradient_input)
    memory = model.encoder(gradient_input, padding_mask)
    logits = model.decoder(decoder_tokens, memory, padding_mask)
    assert positioned.shape == memory.shape == frames.shape
    assert logits.shape == (*targets.shape, config.vocab_size)
    assert torch.isfinite(logits).all()
    token_loss(logits, targets, config.pad_id).backward()
    gradient_norm = check_gradients(model)
    assert gradient_input.grad is not None
    assert torch.isfinite(gradient_input.grad).all()
    assert gradient_input.grad[~padding_mask].abs().sum() > 0
    print(f"Frames / positions / encoder: {tuple(frames.shape)}")
    print(f"Decoder logits: {tuple(logits.shape)}")
    print(f"Backward check passed; parameter gradient norm: {gradient_norm:.4f}")

    model.eval()
    with torch.no_grad():
        initial_loss = token_loss(model(frames, decoder_tokens, padding_mask),
                                  targets, config.pad_id).item()
    before = model.decoder.output.weight.detach().clone()
    for _ in range(args.steps):
        train_step(model, optimizer, frames, tokens, padding_mask)
    assert not torch.equal(before, model.decoder.output.weight)
    model.eval()
    with torch.no_grad():
        expected = model(frames, decoder_tokens, padding_mask)
        final_loss = token_loss(expected, targets, config.pad_id).item()
    print(f"Fixed synthetic batch, {args.steps} steps: loss {initial_loss:.4f} -> {final_loss:.4f}")

    save_checkpoint(args.checkpoint, model, optimizer, step=args.steps)
    restored, restored_optimizer, step = load_checkpoint(args.checkpoint)
    restored.eval()
    with torch.no_grad():
        torch.testing.assert_close(restored(frames, decoder_tokens, padding_mask), expected)
    assert step == args.steps
    # Actually exercise the restored optimizer, rather than only inspecting its state.
    train_step(restored, restored_optimizer, frames, tokens, padding_mask)
    print(f"Checkpoint reload and resumed training passed: {args.checkpoint}")
    print("Synthetic plumbing checks only; no translation accuracy is measured.")


if __name__ == "__main__":
    main()

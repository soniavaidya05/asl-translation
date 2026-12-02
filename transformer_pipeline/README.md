# Transformer pipeline

This module implements the encoder-decoder. It currently runs on
synthetic frame embeddings and token IDs, with no dataset, tokenizer, or downloads
at runtime. The default model has one encoder layer and one decoder layer.

## Run it

From the repository root, using Python 3.10+ and PyTorch 2.10+:

```bash
python3 -m pip install -r transformer_pipeline/requirements.txt
python3 -m transformer_pipeline.demo
python3 -m unittest discover -s transformer_pipeline/tests -v
```

Skip installation if PyTorch is already installed. The demo uses CPU, a fixed
seed, and a small model. It checks shapes and backward gradients, trains on one
fixed synthetic batch for 100 steps, verifies parameters changed, saves a
checkpoint, checks restored predictions, and runs a resumed training step.

```bash
python3 -m transformer_pipeline.demo --steps 200 --checkpoint /tmp/asl-demo.pt
```

The default checkpoint is `transformer_pipeline/artifacts/synthetic.pt` (ignored
by Git). Running the demo again overwrites that demo checkpoint.

## What each file does

| File | Purpose |
| --- | --- |
| `model.py` | Configuration, sinusoidal positions, reusable encoder, text decoder, combined model |
| `training.py` | Teacher forcing, cross entropy, gradient checks, optimizer step, checkpoint save/load |
| `synthetic.py` | Two examples with different frame and text lengths, including padding |
| `demo.py` | End-to-end executable check |

## Tensor interfaces

All modules use batch-first tensors. `B` is batch size, `T` is frame count,
`D` is `d_model`, `L` is text input length, `M` is memory length, and `V` is
vocabulary size. Position means frame/time index, not a keypoint's coordinates.

| Value | Shape / type |
| --- | --- |
| Frame embeddings | `[B, T, D]`, floating point |
| Frame padding mask | `[B, T]`, boolean; `True` means ignore this frame |
| Encoder output | `[B, T, D]` |
| Decoder memory (encoder or fusion output) | `[B, M, D]` |
| Memory padding mask | `[B, M]`, boolean; `True` means ignore this position |
| Decoder input token IDs | `[B, L]`, `torch.long` |
| Decoder logits | `[B, L, V]`, floating point |

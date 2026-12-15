# Transformer training

Open [train.ipynb](train.ipynb) and select one strategy:

```python
FUSION_STRATEGY = "early"  # early, cross_channel, bottleneck
```

All three use the same data batches, text decoder, loss, and training functions.
Changing strategy starts a different model; rerun the model-creation cell.

## Setup

From the repository root:

```bash
python3 -m pip install -r transformer_pipeline/requirements.txt
python3 -m jupyterlab transformer_pipeline/train.ipynb
```

Follow [the data instructions](../data_pipeline/README.md) to download How2Sign.
Check paths in `configs/preprocess.yaml`. The notebook can preprocess training
and validation data with `PREPROCESS = True`, or load existing processed files.
The vocabulary is built from training sentences only. There is no fallback to
generated data when files are missing.

## Files

| File | Purpose |
| --- | --- |
| `model.py` | Configuration, positions, encoders, strategy selection, decoder, generation |
| `training.py` | Training step, validation, epoch loop, checkpoints |
| `train.ipynb` | Data loading, run settings, training, plots, example translations |
| `evaluate.py` | Test-set BLEU, no-video baselines, error analysis, model size and decoding time for one checkpoint |
| `compare_seeds.py` | Results over all seeds: mean and sd, bootstrap confidence intervals and tests, shuffled-reference check |
| `evaluate_seeds.ipynb` | Runs `evaluate.py` and `compare_seeds.py` on Colab for the final checkpoints |
| `report.py` | LaTeX tables and figures for one run per model |

The model reuses `models/embed.py`, `cross_channel.py`, and
`src/models/bottleneck.py`. Their existing locations are unchanged.

## Model paths

| Strategy | Visual path |
| --- | --- |
| `early` | Concatenate coordinates → one embedding → positions → encoder |
| `cross_channel` | Separate embeddings → three independent encoders with positions → cross-channel layers → concatenate streams |
| `bottleneck` | Separate embeddings → three independent encoders with positions → bottleneck layers → concatenate streams and tokens |

Early fusion uses `encoder_layers + fusion_layers` encoder layers to match the
proposal's depth rule. The other models use `encoder_layers` per channel, followed
by `fusion_layers`. Bottleneck fusion defaults to two layers and four shared tokens.

All paths return visual memory `[B, M, D]` and its boolean padding mask `[B, M]`.
The same decoder design attends to that memory and returns logits `[B, L, V]`.
For equal channel lengths `T`, memory length is `T`, `3*T`, or
`3*T + bottleneck_tokens`, respectively.

The existing cross-channel attention uses one attention head and no attention
dropout. The bottleneck layers use GELU; the regular encoder uses ReLU. These
implementation differences are preserved, so depth matching alone does not make
the architectures identical in parameter count or computation. The notebook
prints parameter counts and records epoch time for comparison.

## Batch format

The model accepts the dictionary produced by `data_pipeline.dataset.add_padding`:

| Key | Shape |
| --- | --- |
| `hands` | `[B, T, 84]` normalized x/y coordinates |
| `face` | `[B, T, 140]` normalized x/y coordinates |
| `body` | `[B, T, 26]` normalized x/y coordinates |
| `frame_pad_mask` | `[B, T]`, boolean; True means sequence padding |
| `tokens` | `[B, L]`, integer token IDs including BOS/EOS/PAD |
| `target_pad_mask` | `[B, L]`, provided by loader; decoder derives its shifted mask from token IDs |
| `clip_ids` | List of clip identifiers |

All channels must describe the same frames and contain finite values. Embedding
batch normalization excludes padding. Do not add positional encoding upstream;
each encoder already adds it once. A missing keypoint is not a padded frame.

The default width is 128, with one channel encoder layer and one decoder layer.
`max_len` defaults to 4096 and bounds input frame/text lengths. Longer clips need
a larger limit or a consistent preprocessing policy; a larger limit also permits
more expensive attention. No frames are silently truncated.

## Training and checkpoints

Training shifts full text sequences into previous-token inputs and next-token
targets. Cross entropy ignores PAD. One optimizer step updates the embeddings,
encoders, fusion module, and decoder together. Validation uses evaluation mode
without gradients, and epoch losses are averaged by valid target-token counts.

The notebook saves runs under `output/<strategy>/<run_name>/`:

- `latest.pt`: model, Adam state, configuration, vocabulary, epoch, step, loss history.
- `best.pt`: the checkpoint with the lowest validation loss.
- `history.csv` and `loss.png`: saved by the notebook's results cell.

Set `RESUME = True` with the same configuration and vocabulary to continue a run.
`EPOCHS` is the total desired epoch count. The saved optimizer settings are restored.
Checkpoints do not restore exact random states or shuffled batch order. Old
single-stream checkpoints are rejected because the model architecture has changed.

Generation starts at BOS and greedily predicts until EOS or the token limit.
Example translations are not a BLEU evaluation. The notebook uses validation
data for development; the held-out test split is reserved for final evaluation.

## Checks

```bash
python3 -m unittest discover -s tests -v
```

Tests exercise all three strategies, shapes and gradients, padding invariance,
decoder causality, token-weighted validation, training updates, checkpoint reload
and resume, and EOS generation. Small generated tensors are confined to tests.
`tests/test_evaluate.py` and `tests/test_compare_seeds.py` cover the evaluation code.

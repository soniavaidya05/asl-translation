import copy
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from data_pipeline.dataset import add_padding
from data_pipeline.normalize import normalize_body, zero_fill
from transformer_pipeline import ModelConfig, SignToTextModel
from transformer_pipeline.training import (
    check_gradients, fit, load_checkpoint, run_epoch, teacher_forcing_tokens,
    token_loss, train_step,
)


STRATEGIES = ("early", "cross_channel", "bottleneck")


def make_batch():
    samples = []
    for index, length in enumerate((5, 3)):
        sample = {name: torch.randn(length, width)
                  for name, width in (("hands", 84), ("face", 140), ("body", 26))}
        sample["tokens"] = torch.tensor([1, 4, 5, 2] if index == 0 else [1, 6, 2])
        sample["clip_id"] = str(index)
        samples.append(sample)
    return add_padding(samples)


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(42)
        self.config = ModelConfig(d_model=16, dim_feedforward=32, dropout=0,
                                  vocab_size=8, max_len=32)
        self.batch = make_batch()

    def test_configuration(self):
        with self.assertRaises(ValueError):
            replace(self.config, fusion_strategy="cross")
        with self.assertRaises(ValueError):
            replace(self.config, fusion_layers=0)

    def test_all_strategies_shapes_and_gradients(self):
        for strategy in STRATEGIES:
            with self.subTest(strategy=strategy):
                batch = copy.deepcopy(self.batch)
                for name in ("hands", "face", "body"):
                    batch[name].requires_grad_()
                model = SignToTextModel(replace(self.config, fusion_strategy=strategy))
                memory, mask = model.encode(batch)
                length = {"early": 5, "cross_channel": 15, "bottleneck": 19}[strategy]
                self.assertEqual(memory.shape, (2, length, 16))
                self.assertEqual(mask.shape, (2, length))
                inputs, targets = teacher_forcing_tokens(batch["tokens"])
                logits = model.decoder(inputs, memory, mask)
                self.assertEqual(logits.shape, (2, 3, 8))
                token_loss(logits, targets, 0).backward()
                self.assertGreater(check_gradients(model), 0)
                for name in ("hands", "face", "body"):
                    self.assertTrue(torch.isfinite(batch[name].grad).all())
                    self.assertGreater(batch[name].grad.abs().sum().item(), 0)
                if strategy == "early":
                    self.assertEqual(len(model.encoder.layers.layers), 3)
                    self.assertEqual(model.embedding.linear.in_features, 250)
                else:
                    weights = [encoder.layers.layers[0].self_attn.in_proj_weight
                               for encoder in model.encoders.values()]
                    self.assertEqual(len({weight.data_ptr() for weight in weights}), 3)
                    if strategy == "bottleneck":
                        self.assertFalse(mask[:, -4:].any())

    def test_padded_coordinates_do_not_change_predictions_or_batch_norm(self):
        changed = copy.deepcopy(self.batch)
        mask = self.batch["frame_pad_mask"]
        for name in ("hands", "face", "body"):
            changed[name][mask] = 10000
        for strategy in STRATEGIES:
            with self.subTest(strategy=strategy):
                model = SignToTextModel(replace(self.config, fusion_strategy=strategy))
                other = copy.deepcopy(model)
                inputs = self.batch["tokens"][:, :-1]
                torch.testing.assert_close(model(self.batch, inputs), other(changed, inputs))
                for name, value in model.named_buffers():
                    if "running_" in name:
                        torch.testing.assert_close(value, dict(other.named_buffers())[name])

    def test_decoder_is_causal(self):
        for strategy in STRATEGIES:
            with self.subTest(strategy=strategy):
                model = SignToTextModel(replace(self.config, fusion_strategy=strategy)).eval()
                inputs = self.batch["tokens"][:, :-1]
                changed = inputs.clone()
                changed[:, 2] = 7
                with torch.no_grad():
                    first = model(self.batch, inputs)
                    second = model(self.batch, changed)
                torch.testing.assert_close(first[:, :2], second[:, :2])
                self.assertFalse(torch.allclose(first[:, 2], second[:, 2]))

    def test_validation_averages_by_token_count_without_updating_weights(self):
        model = SignToTextModel(self.config).eval()
        one = {key: value[:1] for key, value in self.batch.items()}
        batches = [self.batch, one]
        losses, counts = [], []
        with torch.no_grad():
            for batch in batches:
                inputs, targets = teacher_forcing_tokens(batch["tokens"])
                losses.append(token_loss(model(batch, inputs), targets, 0).item())
                counts.append(targets.ne(0).sum().item())
        before = copy.deepcopy(model.state_dict())
        result = run_epoch(model, batches)
        expected = sum(loss * count for loss, count in zip(losses, counts)) / sum(counts)
        self.assertAlmostEqual(result["loss"], expected)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, before[name])

    def test_training_checkpoints_and_resume_for_every_strategy(self):
        vocab = ["<pad>", "<bos>", "<eos>", "<unk>", "a", "b", "c", "d"]
        with tempfile.TemporaryDirectory() as directory:
            for strategy in STRATEGIES:
                with self.subTest(strategy=strategy):
                    model = SignToTextModel(replace(self.config, fusion_strategy=strategy))
                    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
                    before = model.decoder.output.weight.detach().clone()
                    path = Path(directory) / strategy
                    history = fit(model, optimizer, [self.batch], [self.batch], vocab, 1, path)
                    self.assertFalse(torch.equal(before, model.decoder.output.weight))
                    restored, restored_optimizer, state = load_checkpoint(path / "latest.pt")
                    self.assertEqual(restored.config, model.config)
                    self.assertEqual(state["vocab"], vocab)
                    self.assertEqual(state["step"], 1)
                    self.assertTrue((path / "best.pt").exists())
                    restored.eval()
                    model.eval()
                    with torch.no_grad():
                        inputs = self.batch["tokens"][:, :-1]
                        torch.testing.assert_close(model(self.batch, inputs), restored(self.batch, inputs))
                    train_step(model, optimizer, self.batch)
                    train_step(restored, restored_optimizer, self.batch)
                    for original, loaded in zip(model.parameters(), restored.parameters()):
                        torch.testing.assert_close(original, loaded)
                    # Resume from the saved state, including completed epochs and steps.
                    restored, restored_optimizer, state = load_checkpoint(path / "latest.pt")
                    history = fit(restored, restored_optimizer, [self.batch], [self.batch],
                                  vocab, 2, path, state)
                    self.assertEqual([row["epoch"] for row in history], [1, 2])
                    _, _, state = load_checkpoint(path / "latest.pt")
                    self.assertEqual(state["step"], 2)

    def test_generation_stops_at_eos_for_every_strategy(self):
        for strategy in STRATEGIES:
            with self.subTest(strategy=strategy):
                model = SignToTextModel(replace(self.config, fusion_strategy=strategy))
                with torch.no_grad():
                    model.decoder.output.weight.zero_()
                    model.decoder.output.bias.zero_()
                    model.decoder.output.bias[2] = 100
                generated = model.generate(self.batch, max_tokens=5)
                self.assertEqual(generated.tolist(), [[1, 2], [1, 2]])

    def test_invalid_clips_are_rejected(self):
        model = SignToTextModel(self.config)
        batch = copy.deepcopy(self.batch)
        batch["frame_pad_mask"][0] = True
        with self.assertRaises(ValueError):
            model.encode(batch)
        batch = copy.deepcopy(self.batch)
        batch["hands"][0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            model.encode(batch)

    def test_zero_reference_distance_produces_zero_coordinates(self):
        body = np.ones((15, 13, 3), dtype=np.float32)
        body[:, 0, 0] = 2
        normalized = zero_fill({"body": normalize_body(body)})["body"]
        self.assertTrue(np.isfinite(normalized).all())
        self.assertTrue((normalized == 0).all())


if __name__ == "__main__":
    unittest.main()

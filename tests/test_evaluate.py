import unittest

import torch

from data_pipeline.dataset import add_padding
from transformer_pipeline import ModelConfig, SignToTextModel
from transformer_pipeline.evaluate import (
    baseline_predictions, bleu_scores, count_params, error_analysis, normalize, predict,
)


class EvaluateTests(unittest.TestCase):
    def test_bleu_perfect_and_wrong(self):
        refs = ["the dog is happy today", "i want to cook dinner now"]
        self.assertAlmostEqual(bleu_scores(refs, refs)["bleu4"], 100, places=4)
        self.assertLess(bleu_scores(["x y z", "x y z"], refs)["bleu4"], 1)

    def test_normalize_keeps_unknown_words(self):
        # references are scored as real words, not <unk>
        self.assertEqual(normalize("Hello, Zyx!"), "hello , zyx !")

    def test_baselines(self):
        train = ["hello there", "hello there", "good morning friend"]
        preds = baseline_predictions(train, 2)
        self.assertEqual(preds["most_common_sentence"], ["hello there"] * 2)
        self.assertEqual(len(preds["most_common_words"][0].split()), 2)  # avg train length

    def test_error_analysis(self):
        rows = [{"clip_id": "a", "reference": "hello there", "prediction": "hello there", "num_frames": 10},
                {"clip_id": "b", "reference": "good good morning", "prediction": "the the", "num_frames": 10}]
        a = error_analysis(rows, ["hello there"])
        self.assertEqual(a["unique_predictions"], 2)
        self.assertEqual(a["copied_from_train_share"], 0.5)
        self.assertEqual(a["repeated_word_share"], 0.5)
        self.assertEqual(a["sentence_bleu_by_ref_length"]["short (<=8 words)"]["n"], 2)

    def test_predict_with_real_model(self):
        torch.manual_seed(42)
        vocab = ["<pad>", "<bos>", "<eos>", "<unk>", "hello", "there"]
        samples = []
        for i, length in enumerate((5, 3)):
            s = {name: torch.randn(length, w) for name, w in (("hands", 84), ("face", 140), ("body", 26))}
            s["tokens"] = torch.tensor([1, 4, 5, 2])
            s["clip_id"] = f"c{i}"
            samples.append(s)
        sentences = {"c0": "Hello there.", "c1": "Hello."}
        for strategy in ("early", "cross_channel", "bottleneck"):
            model = SignToTextModel(ModelConfig(fusion_strategy=strategy, d_model=16, dim_feedforward=32,
                                                vocab_size=len(vocab), dropout=0))
            rows = predict(model, [add_padding(samples)], vocab, sentences, max_tokens=5)
            self.assertEqual([r["clip_id"] for r in rows], ["c0", "c1"])
            self.assertEqual(rows[0]["reference"], "hello there .")
            self.assertEqual(rows[1]["num_frames"], 3)
            total, parts = count_params(model)
            self.assertEqual(total, sum(p.numel() for p in model.parameters()))
            self.assertIn("decoder", parts)


if __name__ == "__main__":
    unittest.main()

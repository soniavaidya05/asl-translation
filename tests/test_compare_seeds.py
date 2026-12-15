import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
from sacrebleu.metrics import BLEU

from transformer_pipeline import compare_seeds
from transformer_pipeline.compare_seeds import (
    bootstrap, corpus_bleu4, load_runs, repeats_phrase, sentence_stats, shuffled_bleu, uncommon_word_share,
)

REFS = ["hi , my name is anna .", "today we will cook pasta with tomato sauce .",
        "you want to hold the brush lightly .", "this is how you tie a fishing knot ."]
HYPS = ["hi , my name is john .", "today we will make pasta with sauce .",
        "you want to hold it lightly .", "so , you want to do this ."]


class CompareSeedsTests(unittest.TestCase):
    def test_sentence_stats_add_up_to_corpus_bleu(self):
        # summing per-sentence counts must give the same score as SacreBLEU on the whole corpus
        expected = BLEU().corpus_score(HYPS, [REFS]).score
        self.assertAlmostEqual(corpus_bleu4(sentence_stats(HYPS, REFS)), expected, places=6)

    def test_bootstrap_scores_models_on_the_same_samples(self):
        stats = {"a": [sentence_stats(REFS, REFS)], "b": [sentence_stats(HYPS, REFS)]}
        rng = np.random.default_rng(0)
        samples = [rng.integers(0, len(REFS), len(REFS)) for _ in range(50)]
        boot = bootstrap(stats, samples)
        self.assertTrue(np.allclose(boot["a"], 100))
        self.assertTrue((boot["a"] > boot["b"]).all())

    def test_shuffled_references(self):
        # perfect predictions lose most of their score once the references are shuffled
        real = BLEU().corpus_score(REFS, [REFS]).score
        mean, share = shuffled_bleu(REFS, REFS, 50, np.random.default_rng(1))
        self.assertLess(mean, real / 2)
        # only the identity permutation (1 in 24) can match the real score
        self.assertLess(share, 0.2)

    def test_repeats_phrase(self):
        self.assertTrue(repeats_phrase("a little bit of a little bit"))
        self.assertFalse(repeats_phrase("a little bit of salt"))
        self.assertFalse(repeats_phrase("hi"))

    def test_uncommon_word_share(self):
        refs, hyps = ["pasta is good", "horses are fast"], ["pasta is bad", "cars are slow"]
        self.assertAlmostEqual(uncommon_word_share(hyps, refs, top=0), 0.5)
        # once every reference word counts as common, nothing is left to match
        self.assertAlmostEqual(uncommon_word_share(hyps, refs, top=6), 0.0)


def write_run(folder: Path, hyps: list[str], bleu4: float) -> None:
    folder.mkdir(parents=True)
    with open(folder / "predictions_test.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["clip_id", "reference", "prediction"])
        w.writeheader()
        w.writerows({"clip_id": f"c{i}", "reference": r, "prediction": h} for i, (r, h) in enumerate(zip(REFS, hyps)))
    history = [{"epoch": e, "train_loss": 5.0 - e, "val_loss": 4.5 - e / 10, "seconds": 1.0} for e in (1, 2)]
    ev = {"bleu": {f"bleu{n}": bleu4 for n in range(1, 5)}, "best_epoch": 2, "history": history,
          "avg_epoch_seconds": 1.0, "ms_per_clip": 1.0, "params_total": 10, "params_by_part": {"decoder": 5},
          "error_analysis": {"unique_predictions": 4, "most_common_prediction_share": 0.25,
                             "copied_from_train_share": 0.0, "avg_pred_len": 7.0},
          "baselines": {"most_common_words": {f"bleu{n}": 0.0 for n in range(1, 5)}}}
    (folder / "eval_test.json").write_text(json.dumps(ev))


class CompareSeedsCliTests(unittest.TestCase):
    def test_end_to_end_on_fake_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for seed in ("seed1", "seed2"):
                write_run(root / "early" / seed, HYPS, 20.0)
                write_run(root / "bottleneck" / seed, REFS, 100.0)
            argv = ["compare_seeds", str(root), "--bootstrap", "20", "--shuffles", "5"]
            with mock.patch("sys.argv", argv), redirect_stdout(io.StringIO()) as out:
                compare_seeds.main()
            summary = json.loads((root / "seed_summary.json").read_text())
            self.assertEqual(summary["models"]["bottleneck"]["runs"], ["seed1", "seed2"])
            self.assertEqual(summary["paired_bootstrap"]["bottleneck > early"]["p"], 0.0)
            self.assertIn("bottleneck > early", out.getvalue())

    def test_runs_on_different_clips_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_run(root / "early" / "seed1", HYPS, 1.0)
            write_run(root / "bottleneck" / "seed1", HYPS, 1.0)
            rows = (root / "bottleneck" / "seed1" / "predictions_test.csv").read_text().splitlines()
            (root / "bottleneck" / "seed1" / "predictions_test.csv").write_text("\n".join(rows[:-1]))
            with self.assertRaises(SystemExit):
                load_runs(root)


if __name__ == "__main__":
    unittest.main()

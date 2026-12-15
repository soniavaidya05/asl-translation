"""Compare the three fusion models over all their seeds.

Run evaluate.py on every checkpoint first, then from the repo root:
    python -m transformer_pipeline.compare_seeds output

output/ should have one folder per run: output/<fusion>/<run>/eval_test.json and predictions_test.csv.
Prints the results and saves them to output/seed_summary.json.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sacrebleu.metrics import BLEU

FUSIONS = ["early", "cross_channel", "bottleneck"]
BLEU4 = BLEU(force=True)


def load_runs(root: Path) -> dict[str, list[dict]]:
    """Loads eval_test.json and the predictions of every run, grouped by fusion."""
    runs = {}
    for fusion in FUSIONS:
        for path in sorted((root / fusion).glob("*/eval_test.json")):
            with open(path.parent / "predictions_test.csv") as f:
                preds = {row["clip_id"]: row for row in csv.DictReader(f)}
            runs.setdefault(fusion, []).append(
                {"name": path.parent.name, "eval": json.loads(path.read_text()), "preds": preds})
    if not runs:
        raise SystemExit(f"no runs found in {root}")
    # every run has to be scored on the same clips, otherwise the comparison is unfair
    if len({frozenset(r["preds"]) for seeds in runs.values() for r in seeds}) > 1:
        raise SystemExit("runs were evaluated on different clips")
    return runs


def sentence_stats(hyps: list[str], refs: list[str]) -> np.ndarray:
    """BLEU counts for each sentence (matches, totals, lengths).

    Adding up the rows for any set of sentences gives the BLEU of that set,
    so we can score thousands of resampled test sets quickly.
    """
    rows = []
    for hyp, ref in zip(hyps, refs):
        s = BLEU4.corpus_score([hyp], [[ref]])
        rows.append([*s.counts, *s.totals, s.sys_len, s.ref_len])
    return np.array(rows, dtype=np.int64)


def corpus_bleu4(stats: np.ndarray) -> float:
    t = [int(x) for x in stats.sum(axis=0)]
    return BLEU.compute_bleu(correct=t[:4], total=t[4:8], sys_len=t[8], ref_len=t[9],
                             smooth_method="exp").score


def bootstrap(stats: dict[str, list[np.ndarray]], samples: list[np.ndarray]) -> dict[str, np.ndarray]:
    """BLEU-4 of each fusion (averaged over its seeds) on every resampled test set.

    All fusions use the same resampled clips, so we can compare them sample by sample.
    """
    return {f: np.array([np.mean([corpus_bleu4(s[idx]) for s in seeds]) for idx in samples])
            for f, seeds in stats.items()}


def shuffled_bleu(hyps: list[str], refs: list[str], perms: int, rng) -> tuple[float, float]:
    """BLEU-4 against shuffled references, and how often a shuffle scores at least the real BLEU-4.

    If the predictions don't depend on the video, shuffling the references shouldn't hurt.
    """
    real = BLEU4.corpus_score(hyps, [refs]).score
    scores = []
    for _ in range(perms):
        order = rng.permutation(len(refs))
        scores.append(BLEU4.corpus_score(hyps, [[refs[j] for j in order]]).score)
    return float(np.mean(scores)), float(np.mean(np.array(scores) >= real))


def repeats_phrase(sentence: str) -> bool:
    """True if a three-word phrase shows up twice, like 'a little bit of a little bit'."""
    w = sentence.split()
    trigrams = list(zip(w, w[1:], w[2:]))
    return len(set(trigrams)) < len(trigrams)


def uncommon_word_share(hyps: list[str], refs: list[str], top: int = 200) -> float:
    """Share of predictions that contain a less common word (4+ letters) from their own reference.

    Common words like 'going' or 'make' don't count, so a hit means the model got part of the topic.
    """
    common = {w for w, _ in Counter(w for r in refs for w in r.split()).most_common(top)}
    hits = 0
    for hyp, ref in zip(hyps, refs):
        topic_words = {w for w in ref.split() if len(w) >= 4 and w.isalpha() and w not in common}
        hits += bool(topic_words & set(hyp.split()))
    return hits / len(refs)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path, help="folder with <fusion>/<run>/eval_test.json")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--shuffles", type=int, default=200, help="shuffles per run")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    runs = load_runs(args.root)
    first = next(iter(runs.values()))[0]
    ids = sorted(first["preds"])
    refs = [first["preds"][i]["reference"] for i in ids]
    hyps = {f: [[r["preds"][i]["prediction"] for i in ids] for r in seeds] for f, seeds in runs.items()}

    rng = np.random.default_rng(args.seed)
    samples = [rng.integers(0, len(ids), len(ids)) for _ in range(args.bootstrap)]
    stats = {f: [sentence_stats(h, refs) for h in hs] for f, hs in hyps.items()}
    boot = bootstrap(stats, samples)

    summary = {}
    for f, seeds in runs.items():
        evals = [r["eval"] for r in seeds]
        shuffled = [shuffled_bleu(h, refs, args.shuffles, rng) for h in hyps[f]]
        summary[f] = {
            "runs": [r["name"] for r in seeds],
            **{f"bleu{n}": [e["bleu"][f"bleu{n}"] for e in evals] for n in range(1, 5)},
            "bleu4_ci95": [float(x) for x in np.percentile(boot[f], [2.5, 97.5])],
            "shuffled_bleu4": [s[0] for s in shuffled],
            "shuffled_share_at_least_real": [s[1] for s in shuffled],
            "unique_pct": [100 * e["error_analysis"]["unique_predictions"] / len(ids) for e in evals],
            "most_common_pct": [100 * e["error_analysis"]["most_common_prediction_share"] for e in evals],
            "copied_from_train_pct": [100 * e["error_analysis"]["copied_from_train_share"] for e in evals],
            "repeated_phrase_pct": [100 * np.mean([repeats_phrase(x) for x in h]) for h in hyps[f]],
            "uncommon_word_pct": [100 * uncommon_word_share(h, refs) for h in hyps[f]],
            "avg_pred_words": [e["error_analysis"]["avg_pred_len"] for e in evals],
            "best_epoch": [e["best_epoch"] for e in evals],
            "best_val_loss": [min(h["val_loss"] for h in e["history"]) for e in evals],
            "epoch_seconds": [e["avg_epoch_seconds"] for e in evals],
            "ms_per_clip": [e["ms_per_clip"] for e in evals],
        }

    # paired bootstrap: p = share of resampled test sets where the lower model wins or ties
    order = sorted(runs, key=lambda f: np.mean(summary[f]["bleu4"]), reverse=True)
    tests = {}
    for i, hi in enumerate(order):
        for lo in order[i + 1:]:
            tests[f"{hi} > {lo}"] = {"diff": float(np.mean(summary[hi]["bleu4"]) - np.mean(summary[lo]["bleu4"])),
                                     "p": float((boot[hi] - boot[lo] <= 0).mean())}

    baselines = {k: {n: v[n] for n in ("bleu1", "bleu4")} for k, v in first["eval"]["baselines"].items()}
    result = {"test_clips": len(ids), "models": summary, "paired_bootstrap": tests, "baselines": baselines}
    (args.root / "seed_summary.json").write_text(json.dumps(result, indent=2))

    print(f"{len(ids)} test clips, mean ± sd over seeds")
    for name, b in baselines.items():
        print(f"  {name} (no video): BLEU-1 {b['bleu1']:.2f}  BLEU-4 {b['bleu4']:.2f}")
    for f, s in summary.items():
        lo, hi = s["bleu4_ci95"]
        print(f"  {f}: BLEU-1 {np.mean(s['bleu1']):.2f} ± {np.std(s['bleu1'], ddof=1):.2f}"
              f"  BLEU-4 {np.mean(s['bleu4']):.2f} ± {np.std(s['bleu4'], ddof=1):.2f}"
              f"  95% CI [{lo:.2f}, {hi:.2f}]  shuffled {np.mean(s['shuffled_bleu4']):.2f}")
    for k, t in tests.items():
        print(f"  {k}: {t['diff']:+.2f} BLEU-4, p = {t['p']:.4f}")
    print(f"saved to {args.root / 'seed_summary.json'}")


if __name__ == "__main__":
    main()

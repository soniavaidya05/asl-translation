"""BLEU, baselines, training cost, and error analysis for one trained run.

From the repo root, after training a run with train.ipynb:
    python -m transformer_pipeline.evaluate output/bottleneck/run1/best.pt --split test

Writes eval_<split>.json and predictions_<split>.csv next to the checkpoint.
"""
import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
import yaml
from sacrebleu.metrics import BLEU
from torch import nn

from data_pipeline.data_tokenize import EOS, BOS, decode, split_words
from data_pipeline.dataset import get_dataloader
from transformer_pipeline.training import load_checkpoint, move_batch

ROOT = Path(__file__).resolve().parents[1]


def bleu_scores(hyps: list[str], refs: list[str]) -> dict:
    """Corpus BLEU-1 to BLEU-4 with SacreBLEU defaults (13a tokenizer), the same for every model."""
    scores = {}
    for n in range(1, 5):
        result = BLEU(max_ngram_order=n).corpus_score(hyps, [refs])
        scores[f"bleu{n}"] = result.score
    scores["brevity_penalty"] = result.bp
    scores["hyp_words"] = result.sys_len
    scores["ref_words"] = result.ref_len
    return scores


def sentence_bleu(hyp: str, ref: str) -> float:
    # Smoothed, otherwise every short sentence without a 4-gram match scores 0.
    return BLEU(effective_order=True).sentence_score(hyp, [ref]).score


def normalize(sentence: str) -> str:
    """Lowercase and split like the tokenizer, but keep words that are not in the vocabulary."""
    return " ".join(split_words(sentence))


def baseline_predictions(train_sentences: list[str], n: int) -> dict[str, list[str]]:
    """Baselines that never look at the video, showing how much BLEU comes from word frequency alone."""
    most_common_sentence = Counter(train_sentences).most_common(1)[0][0]
    words = Counter(w for s in train_sentences for w in s.split())
    avg_len = round(sum(len(s.split()) for s in train_sentences) / len(train_sentences))
    common_words = " ".join(w for w, _ in words.most_common(avg_len))
    return {"most_common_sentence": [most_common_sentence] * n,
            "most_common_words": [common_words] * n}


def error_analysis(rows: list[dict], train_sentences: list[str] = ()) -> dict:
    """Summarize predictions; each row has clip_id, reference, prediction, and num_frames."""
    preds = [r["prediction"] for r in rows]
    counts = Counter(preds)
    train_set = set(train_sentences)
    for r in rows:
        r["sentence_bleu"] = sentence_bleu(r["prediction"], r["reference"])

    by_len = {"short (<=8 words)": [], "medium (9-16)": [], "long (>16)": []}
    for r in rows:
        n = len(r["reference"].split())
        key = "short (<=8 words)" if n <= 8 else "medium (9-16)" if n <= 16 else "long (>16)"
        by_len[key].append(r)

    repeated = 0
    for p in preds:
        words = p.split()
        if any(words[i] == words[i + 1] for i in range(len(words) - 1)):
            repeated += 1

    def avg(subset: list[dict]) -> float | None:
        return sum(r["sentence_bleu"] for r in subset) / len(subset) if subset else None

    return {
        "num_examples": len(rows),
        "unique_predictions": len(counts),
        # A high share means the model ignores the video and repeats one sentence.
        "most_common_prediction": counts.most_common(1)[0][0],
        "most_common_prediction_share": counts.most_common(1)[0][1] / len(rows),
        "copied_from_train_share": sum(p in train_set for p in preds) / len(rows),
        "empty_share": sum(not p.strip() for p in preds) / len(rows),
        "repeated_word_share": repeated / len(rows),
        "avg_pred_len": sum(len(p.split()) for p in preds) / len(rows),
        "avg_ref_len": sum(len(r["reference"].split()) for r in rows) / len(rows),
        "sentence_bleu_by_ref_length": {k: {"n": len(v), "avg_bleu": avg(v)} for k, v in by_len.items()},
    }


def predict(model: nn.Module, loader, vocab: list[str], sentences: dict[str, str],
            max_tokens: int) -> list[dict]:
    """Greedy-decode every clip in the loader and pair it with its normalized reference."""
    device = next(model.parameters()).device
    rows = []
    for batch in loader:
        batch = move_batch(batch, device)
        out = model.generate(batch, BOS, EOS, max_tokens).cpu()
        lengths = (~batch["frame_pad_mask"]).sum(dim=1)
        for i, clip_id in enumerate(batch["clip_ids"]):
            rows.append({"clip_id": clip_id,
                         "reference": normalize(sentences[clip_id]),
                         "prediction": decode(out[i].tolist(), vocab),
                         "num_frames": int(lengths[i])})
    return rows


def count_params(model: nn.Module) -> tuple[int, dict[str, int]]:
    """Total parameters and a breakdown by top-level module (embedding, encoder, fusion, decoder)."""
    parts = {}
    for name, p in model.named_parameters():
        part = name.split(".")[0]
        parts[part] = parts.get(part, 0) + p.numel()
    return sum(parts.values()), parts


def sync(device: torch.device) -> None:
    # CUDA runs asynchronously, so wait before reading the clock.
    if device.type == "cuda":
        torch.cuda.synchronize()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path, help="best.pt from train.ipynb")
    p.add_argument("--split", default="test", choices=["training", "validation", "test"])
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=60)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available() else "cpu")
    model, _, state = load_checkpoint(args.checkpoint, device)
    model.eval()
    vocab = state["vocab"]
    word_to_id = {w: i for i, w in enumerate(vocab)}

    data_dir = ROOT / yaml.safe_load((ROOT / "configs" / "preprocess.yaml").read_text())["processed_dir"]
    index = data_dir / args.split / "index.csv"
    if not index.exists():
        raise SystemExit(f"{index} is missing. Preprocess the split first, e.g.\n"
                         f"  python -c \"from data_pipeline.preprocess import preprocess_data; "
                         f"preprocess_data('{args.split}')\"")
    df = pd.read_csv(index)
    sentences = dict(zip(df["clip_id"], df["sentence"]))
    train_sentences = [normalize(s) for s in pd.read_csv(data_dir / "training" / "index.csv")["sentence"]]
    loader = get_dataloader(data_dir, args.split, word_to_id, batch_size=args.batch_size)

    sync(device)
    start = time.perf_counter()
    rows = predict(model, loader, vocab, sentences, args.max_tokens)
    sync(device)
    ms_per_clip = 1000 * (time.perf_counter() - start) / len(rows)

    refs = [r["reference"] for r in rows]
    baselines = {name: bleu_scores(preds, refs)
                 for name, preds in baseline_predictions(train_sentences, len(refs)).items()}
    analysis = error_analysis(rows, train_sentences)
    total, parts = count_params(model)
    history = state["history"]

    out_dir = args.checkpoint.parent
    with open(out_dir / f"predictions_{args.split}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: -r["sentence_bleu"]))

    results = {
        "fusion": model.config.fusion_strategy, "split": args.split, "checkpoint": str(args.checkpoint),
        "config": state["config"], "best_epoch": state["epoch"], "epochs_run": len(history),
        "history": history,
        "avg_epoch_seconds": sum(h["seconds"] for h in history) / len(history),
        "params_total": total, "params_by_part": parts,
        "device": str(device), "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "ms_per_clip": ms_per_clip,
        "bleu": bleu_scores([r["prediction"] for r in rows], refs),
        "baselines": baselines,
        "error_analysis": analysis,
    }
    (out_dir / f"eval_{args.split}.json").write_text(json.dumps(results, indent=2))
    b = results["bleu"]
    print(f"{results['fusion']} on {args.split} ({len(rows)} clips): BLEU-1 {b['bleu1']:.2f}  BLEU-4 {b['bleu4']:.2f}"
          f"  | no-video baseline BLEU-1 {baselines['most_common_words']['bleu1']:.2f}"
          f"  BLEU-4 {baselines['most_common_words']['bleu4']:.2f}")
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()

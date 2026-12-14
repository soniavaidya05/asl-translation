"""Tables, loss curves, and examples for the report and README, from the three evaluated runs.

    python -m transformer_pipeline.report output/early/run1 output/cross_channel/run1 output/bottleneck/run1

Each run folder needs eval_test.json (from evaluate.py). eval_validation.json is used too if it's there.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = {"early": "Early fusion", "cross_channel": "Cross-channel attention", "bottleneck": "Bottleneck fusion"}
MACRO = {"early": "Early", "cross_channel": "Cross", "bottleneck": "Bottleneck"}


def load(run_dirs: list[str]) -> dict[str, dict]:
    runs = {}
    for d in map(Path, run_dirs):
        test = json.loads((d / "eval_test.json").read_text())
        val_path = d / "eval_validation.json"
        test["val_bleu4"] = json.loads(val_path.read_text())["bleu"]["bleu4"] if val_path.exists() else None
        test["dir"] = d
        runs[test["fusion"]] = test
    # Keep the same order as the paper.
    return {f: runs[f] for f in NAMES if f in runs}


def results_table(runs: dict[str, dict]) -> str:
    lines = [r"\begin{tabular}{lcccc|c}", r"\toprule",
             r"Model & BLEU-1 & BLEU-2 & BLEU-3 & BLEU-4 & Val BLEU-4 \\", r"\midrule"]
    labels = {"most_common_sentence": "Most common train sentence",
              "most_common_words": "Most frequent train words"}
    for name, b in next(iter(runs.values()))["baselines"].items():
        lines.append(f"{labels[name]} & " + " & ".join(f"{b[f'bleu{n}']:.2f}" for n in range(1, 5)) + r" & -- \\")
    lines.append(r"\midrule")
    for f, r in runs.items():
        val = "--" if r["val_bleu4"] is None else f"{r['val_bleu4']:.2f}"
        lines.append(f"{NAMES[f]} & " + " & ".join(f"{r['bleu'][f'bleu{n}']:.2f}" for n in range(1, 5))
                     + f" & {val} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def cost_table(runs: dict[str, dict]) -> str:
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Model & Params & Before decoder & s/epoch & ms/clip \\", r"\midrule"]
    for f, r in runs.items():
        # Everything except the shared decoder, i.e. the part that differs between models.
        before = r["params_total"] - r["params_by_part"]["decoder"]
        lines.append(f"{NAMES[f]} & {r['params_total'] / 1e6:.2f}M & {before / 1e6:.2f}M & "
                     f"{r['avg_epoch_seconds']:.0f} & {r['ms_per_clip']:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def error_table(runs: dict[str, dict]) -> str:
    lines = [r"\begin{tabular}{l" + "c" * len(runs) + "}", r"\toprule",
             "Statistic & " + " & ".join(NAMES[f] for f in runs) + r" \\", r"\midrule"]
    stats = [("Unique predictions (\\%)", lambda a: 100 * a["unique_predictions"] / a["num_examples"]),
             ("Most common prediction (\\%)", lambda a: 100 * a["most_common_prediction_share"]),
             ("Copied a train sentence (\\%)", lambda a: 100 * a["copied_from_train_share"]),
             ("Repeated word (\\%)", lambda a: 100 * a["repeated_word_share"]),
             ("Avg.\\ prediction length (words)", lambda a: a["avg_pred_len"])]
    for label, fn in stats:
        lines.append(label + " & " + " & ".join(f"{fn(r['error_analysis']):.1f}" for r in runs.values()) + r" \\")
    lines.append(r"\midrule")
    buckets = next(iter(runs.values()))["error_analysis"]["sentence_bleu_by_ref_length"]
    for b in buckets:
        vals = []
        for r in runs.values():
            v = r["error_analysis"]["sentence_bleu_by_ref_length"][b]["avg_bleu"]
            vals.append("--" if v is None else f"{v:.2f}")
        label = b.replace("<=", r"$\leq$").replace(">", "$>$")
        lines.append(f"Sent.\\ BLEU, {label}, $n$={buckets[b]['n']} & " + " & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def macros(runs: dict[str, dict]) -> str:
    """LaTeX commands such as \\bleuBottleneck, so numbers in the text always match the tables."""
    out = []
    for f, r in runs.items():
        m = MACRO[f]
        out += [f"\\newcommand{{\\bleu{m}}}{{{r['bleu']['bleu4']:.2f}}}",
                f"\\newcommand{{\\bleuOne{m}}}{{{r['bleu']['bleu1']:.2f}}}",
                f"\\newcommand{{\\params{m}}}{{{r['params_total'] / 1e6:.2f}M}}",
                f"\\newcommand{{\\epochSec{m}}}{{{r['avg_epoch_seconds']:.0f}}}",
                f"\\newcommand{{\\bestEpoch{m}}}{{{r['best_epoch']}}}",
                f"\\newcommand{{\\collapse{m}}}{{{100 * r['error_analysis']['most_common_prediction_share']:.1f}}}"]
    first = next(iter(runs.values()))
    out += [f"\\newcommand{{\\bleuBaseline}}{{{first['baselines']['most_common_words']['bleu4']:.2f}}}",
            f"\\newcommand{{\\bleuOneBaseline}}{{{first['baselines']['most_common_words']['bleu1']:.2f}}}",
            f"\\newcommand{{\\numTest}}{{{first['error_analysis']['num_examples']:,}}}",
            f"\\newcommand{{\\gpu}}{{{first['gpu'] or first['device']}}}"]
    return "\n".join(out)


def curves(runs: dict[str, dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for f, r in runs.items():
        epochs = [h["epoch"] for h in r["history"]]
        line, = ax.plot(epochs, [h["train_loss"] for h in r["history"]], label=f"{NAMES[f]} (train)")
        ax.plot(epochs, [h["val_loss"] for h in r["history"]], "--", color=line.get_color(),
                label=f"{NAMES[f]} (val)")
    ax.set(xlabel="Epoch", ylabel="Cross-entropy per token")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)


def examples(runs: dict[str, dict], n: int = 3) -> dict[str, dict]:
    """Best and worst test predictions per model, for the README and the qualitative table."""
    out = {}
    for f, r in runs.items():
        with open(r["dir"] / "predictions_test.csv") as fh:
            rows = list(csv.DictReader(fh))
        out[f] = {"best": rows[:n], "worst": rows[-n:]}
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="run folders, e.g. output/bottleneck/run1")
    p.add_argument("--out", default="output/report_assets")
    args = p.parse_args()
    runs = load(args.runs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "table_results.tex").write_text(results_table(runs))
    (out / "table_cost.tex").write_text(cost_table(runs))
    (out / "table_errors.tex").write_text(error_table(runs))
    (out / "results_macros.tex").write_text(macros(runs))
    (out / "examples.json").write_text(json.dumps(examples(runs), indent=2))
    curves(runs, out / "training_curves.pdf")
    curves(runs, out / "training_curves.png")
    print(f"wrote tables, curves and examples for {list(runs)} to {out}")


if __name__ == "__main__":
    main()

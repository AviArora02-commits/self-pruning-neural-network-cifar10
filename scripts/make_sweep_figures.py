from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


COLORS = {
    "unstructured": "#235789",
    "structured": "#F1D302",
    "hard_concrete": "#ED1C24",
}


def pct(value: float) -> float:
    return value * 100.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", default="outputs/strong_lambda_sweep/sweep_summary.json")
    parser.add_argument("--out-dir", default="figures")
    args = parser.parse_args()

    summary_path = Path(args.summary)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with summary_path.open("r", encoding="utf-8") as f:
        sweep = json.load(f)
    runs = sweep["runs"]

    fig, ax = plt.subplots(figsize=(8, 5.4))
    for gate_type in sorted({run["gate_type"] for run in runs}):
        group = [run for run in runs if run["gate_type"] == gate_type]
        group.sort(key=lambda run: run["threshold_sparsity"])
        x = [pct(run["threshold_sparsity"]) for run in group]
        y = [pct(run["best_test_accuracy"]) for run in group]
        labels = [f"{run['lambda_sparse']:.0e}" for run in group]
        ax.plot(
            x,
            y,
            marker="o",
            linewidth=2.2,
            color=COLORS.get(gate_type, "#111111"),
            label=gate_type.replace("_", " "),
        )
        for xi, yi, label in zip(x, y, labels):
            ax.annotate(label, (xi, yi), textcoords="offset points", xytext=(5, 5), fontsize=8)

    ax.set_title("Accuracy vs. Learned Sparsity")
    ax.set_xlabel("threshold sparsity (%)")
    ax.set_ylabel("best test accuracy (%)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "sweep_accuracy_sparsity.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5.4))
    labels = [f"{run['gate_type'].replace('_', ' ')}\n{run['lambda_sparse']:.0e}" for run in runs]
    drops = [pct(run["hard_prune_drop"]) for run in runs]
    colors = [COLORS.get(run["gate_type"], "#111111") for run in runs]
    ax.bar(range(len(runs)), drops, color=colors)
    ax.axhline(0, color="#111111", linewidth=1)
    ax.set_title("Hard-Prune Accuracy Drop")
    ax.set_ylabel("accuracy drop after hard pruning (percentage points)")
    ax.set_xticks(range(len(runs)))
    ax.set_xticklabels(labels, rotation=70, ha="right", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "hard_prune_drop.png", dpi=200)
    plt.close(fig)

    print(f"wrote {out_dir / 'sweep_accuracy_sparsity.png'}")
    print(f"wrote {out_dir / 'hard_prune_drop.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

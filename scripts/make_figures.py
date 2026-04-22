from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_sparse_mixer.config import ExperimentConfig
from adaptive_sparse_mixer.layers import GatedLinear, HardConcreteLinear, StructuredGatedLinear
from adaptive_sparse_mixer.model import AdaptiveSparseMixer


def save_training_curves(history: list[dict], out: Path) -> None:
    epochs = [row["epoch"] for row in history]
    train_acc = [row["train"]["accuracy"] for row in history]
    test_acc = [row["test_accuracy"] for row in history]
    sparsity = [row["threshold_sparsity"] for row in history]

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(epochs, train_acc, label="train accuracy", color="#235789")
    ax1.plot(epochs, test_acc, label="test accuracy", color="#ED1C24")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("accuracy")
    ax1.set_ylim(0, 1)
    ax2 = ax1.twinx()
    ax2.plot(epochs, sparsity, label="gate sparsity", color="#020100", linestyle="--")
    ax2.set_ylabel("threshold sparsity")
    ax2.set_ylim(0, 1)

    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [line.get_label() for line in lines], loc="lower right")
    ax1.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def collect_gates(model: AdaptiveSparseMixer) -> torch.Tensor:
    gates = []
    for module in model.modules():
        if isinstance(module, HardConcreteLinear):
            gates.append(module.deterministic_gates().detach().cpu().flatten())
        elif isinstance(module, (GatedLinear, StructuredGatedLinear)):
            gates.append(module.gates().detach().cpu().flatten())
    return torch.cat(gates)


def save_gate_histogram(gates: torch.Tensor, threshold: float, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(gates.numpy(), bins=80, color="#235789", alpha=0.88)
    ax.axvline(threshold, color="#ED1C24", linestyle="--", label="prune threshold")
    ax.set_xlabel("gate value")
    ax.set_ylabel("count")
    ax.set_title("Learned gate distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def save_layer_sparsity(model: AdaptiveSparseMixer, threshold: float, out: Path) -> None:
    names = []
    values = []
    for name, module in model.named_modules():
        if isinstance(module, HardConcreteLinear):
            gates = module.deterministic_gates().detach().cpu()
        elif isinstance(module, (GatedLinear, StructuredGatedLinear)):
            gates = module.gates().detach().cpu()
        else:
            continue
        names.append(name.replace(".net.", "."))
        values.append(float((gates < threshold).float().mean().item()))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(range(len(values)), values, color="#F1D302", edgecolor="#071013", linewidth=0.5)
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels(names, rotation=80, ha="right", fontsize=7)
    ax.set_ylim(0, 1)
    ax.set_ylabel("threshold sparsity")
    ax.set_title("Layer-wise learned sparsity")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="outputs/cifar10_quick")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    figure_dir = ROOT / "figures"
    figure_dir.mkdir(exist_ok=True)

    with (run_dir / "config.json").open("r", encoding="utf-8") as f:
        cfg = ExperimentConfig(**json.load(f))
    with (run_dir / "history.json").open("r", encoding="utf-8") as f:
        history = json.load(f)
    with (run_dir / "summary.json").open("r", encoding="utf-8") as f:
        summary = json.load(f)

    model = AdaptiveSparseMixer(cfg)
    checkpoint = torch.load(summary["checkpoint"], map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state"])

    save_training_curves(history, figure_dir / "training_curves.png")
    gates = collect_gates(model)
    save_gate_histogram(gates, cfg.gate_threshold, figure_dir / "gate_histogram.png")
    save_layer_sparsity(model, cfg.gate_threshold, figure_dir / "sparsity_by_layer.png")

    print(f"wrote figures to {figure_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

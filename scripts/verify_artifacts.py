from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_sparse_mixer.config import ExperimentConfig
from adaptive_sparse_mixer.data import build_loaders
from adaptive_sparse_mixer.metrics import accuracy, gate_stats, hard_prune_accuracy
from adaptive_sparse_mixer.model import AdaptiveSparseMixer


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="outputs/cifar10_quick")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    config_path = run_dir / "config.json"
    summary_path = run_dir / "summary.json"
    if not config_path.exists() or not summary_path.exists():
        print(f"missing config or summary in {run_dir}", file=sys.stderr)
        return 2

    with config_path.open("r", encoding="utf-8") as f:
        cfg = ExperimentConfig(**json.load(f))
    with summary_path.open("r", encoding="utf-8") as f:
        summary = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, test_loader = build_loaders(cfg)

    model = AdaptiveSparseMixer(cfg).to(device)
    checkpoint = torch.load(summary["checkpoint"], map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])

    live_acc = accuracy(model, test_loader, device)
    live_hard_acc = hard_prune_accuracy(model, test_loader, device, cfg.gate_threshold)
    live_stats = gate_stats(model, cfg.gate_threshold)

    report = {
        "stored_accuracy": summary["best_test_accuracy"],
        "live_accuracy": live_acc,
        "stored_threshold_sparsity": summary["threshold_sparsity"],
        "live_threshold_sparsity": live_stats.threshold_sparsity,
        "stored_hard_pruned_accuracy": summary["hard_pruned_accuracy"],
        "live_hard_pruned_accuracy": live_hard_acc,
        "accuracy_delta": live_acc - summary["best_test_accuracy"],
        "sparsity_delta": live_stats.threshold_sparsity - summary["threshold_sparsity"],
    }

    with (run_dir / "verification.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

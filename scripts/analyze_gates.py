from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_sparse_mixer.config import ExperimentConfig
from adaptive_sparse_mixer.layers import GatedLinear, HardConcreteLinear, StructuredGatedLinear
from adaptive_sparse_mixer.model import AdaptiveSparseMixer


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="outputs/cifar10_quick")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    with (run_dir / "config.json").open("r", encoding="utf-8") as f:
        cfg = ExperimentConfig(**json.load(f))
    with (run_dir / "summary.json").open("r", encoding="utf-8") as f:
        summary = json.load(f)

    model = AdaptiveSparseMixer(cfg)
    checkpoint = torch.load(summary["checkpoint"], map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state"])

    rows = []
    for name, module in model.named_modules():
        if not isinstance(module, (GatedLinear, StructuredGatedLinear, HardConcreteLinear)):
            continue
        if isinstance(module, HardConcreteLinear):
            gates = module.deterministic_gates().detach().cpu()
        else:
            gates = module.gates().detach().cpu()
        rows.append(
            {
                "layer": name,
                "weights": int(gates.numel()),
                "mean_gate": float(gates.mean().item()),
                "min_gate": float(gates.min().item()),
                "max_gate": float(gates.max().item()),
                "threshold_sparsity": float((gates < cfg.gate_threshold).float().mean().item()),
            }
        )

    with (run_dir / "gate_analysis.json").open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print(f"wrote {run_dir / 'gate_analysis.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

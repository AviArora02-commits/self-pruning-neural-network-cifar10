from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_sparse_mixer.config import load_config


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/cifar10_quick.json")
    parser.add_argument(
        "--lambdas",
        nargs="+",
        type=float,
        default=[0.0, 1e-7, 1e-6, 1e-5],
    )
    parser.add_argument("--name", default="lambda_sweep")
    parser.add_argument(
        "--gate-types",
        nargs="+",
        default=["unstructured"],
        choices=["unstructured", "structured", "hard_concrete"],
    )
    args = parser.parse_args()

    base_cfg = load_config(args.config)
    sweep_dir = Path(base_cfg.output_dir) / args.name
    sweep_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for gate_type in args.gate_types:
        for lam in args.lambdas:
            cfg = copy.deepcopy(base_cfg)
            cfg.gate_type = gate_type
            cfg.lambda_sparse = lam
            cfg.run_name = (
                f"{args.name}_{gate_type}_lambda_{lam:.0e}".replace("+", "")
            )
            cfg_path = sweep_dir / f"{cfg.run_name}.json"
            with cfg_path.open("w", encoding="utf-8") as f:
                json.dump(cfg.to_dict(), f, indent=2)

            print(f"\n=== training {gate_type} lambda={lam:.0e} -> {cfg.run_name} ===")
            cmd = [
                sys.executable,
                str(ROOT / "scripts" / "train.py"),
                "--config",
                str(cfg_path),
            ]
            subprocess.run(cmd, check=True)

            summary_path = Path(cfg.output_dir) / cfg.run_name / "summary.json"
            with summary_path.open("r", encoding="utf-8") as f:
                summary = json.load(f)
            summary["gate_type"] = gate_type
            summaries.append(summary)

    combined = {
        "source_config": str(Path(args.config)),
        "sweep_name": args.name,
        "gate_types": args.gate_types,
        "runs": summaries,
    }
    with (sweep_dir / "sweep_summary.json").open("w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)

    print(f"\nwrote {sweep_dir / 'sweep_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

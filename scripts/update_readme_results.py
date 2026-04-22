from __future__ import annotations

import argparse
import json
from pathlib import Path


START = "<!-- RESULTS_TABLE_START -->"
END = "<!-- RESULTS_TABLE_END -->"


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def row_from_summary(summary: dict) -> str:
    gate_type = summary.get("gate_type", summary.get("config", {}).get("gate_type", "run"))
    lam = summary["lambda_sparse"]
    return (
        f"| `{gate_type}` | `{lam:.0e}` | "
        f"{pct(summary['best_test_accuracy'])} | "
        f"{pct(summary['threshold_sparsity'])} | "
        f"{pct(summary['hard_pruned_accuracy'])} | "
        f"{pct(summary['hard_prune_drop'])} |"
    )


def build_table(results_path: Path) -> str:
    with results_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if "runs" in data:
        runs = data["runs"]
    else:
        runs = [data]

    rows = sorted(
        runs,
        key=lambda r: (
            r.get("gate_type", ""),
            float(r.get("lambda_sparse", 0.0)),
        ),
    )

    lines = [
        START,
        "| gate type | lambda | test accuracy | sparsity | hard-pruned accuracy | accuracy drop |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    lines.extend(row_from_summary(row) for row in rows)
    lines.append(END)
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--readme", default="README.md")
    args = parser.parse_args()

    readme_path = Path(args.readme)
    readme = readme_path.read_text(encoding="utf-8")
    table = build_table(Path(args.results))

    if START not in readme or END not in readme:
        raise SystemExit("README is missing result table markers")

    before = readme.split(START, 1)[0]
    after = readme.split(END, 1)[1]
    readme_path.write_text(before + table + after, encoding="utf-8")
    print(f"updated {readme_path} from {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

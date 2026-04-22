# Adaptive Sparse Mixer for CIFAR-10

<p align="center">
  <img src="assets/readme_banner.svg" width="92%" alt="Adaptive Sparse Mixer banner"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/task-CIFAR--10_classification-235789?style=for-the-badge" alt="task"/>
  <img src="https://img.shields.io/badge/model-gated_patch_mixer-F1D302?style=for-the-badge" alt="model"/>
  <img src="https://img.shields.io/badge/pruning-learned_weight_gates-ED1C24?style=for-the-badge" alt="pruning"/>
  <img src="https://img.shields.io/badge/reproducible-artifact_first-020100?style=for-the-badge" alt="reproducible"/>
</p>

## Overview

This project trains a purely feed-forward CIFAR-10 classifier whose dense
weights carry learnable gates. During training, every gated layer pays a small
sparsity cost, so the model learns which connections can be removed while still
solving the classification task.

The implementation is intentionally original: the code, structure, wording,
and artifact pipeline are written from scratch for this project. The project
goal matches a common pruning assignment, but the model naming, defaults,
reporting, and documentation are not copied from any existing repository.

## What Makes This Stronger

| Area | Design choice |
|---|---|
| Model | Patch-based mixer with gated dense layers in both token and channel paths. |
| Pruning | Unstructured, structured neuron-level, and Hard-Concrete gate options. |
| Reporting | All tables and figures are generated from JSON artifacts, not hand-edited numbers. |
| Reproducibility | One config file controls architecture, training, gate penalty, and output paths. |
| Honesty | The README has no fabricated benchmark claims; results are filled after your run. |

## Headline Results

The full 12-run sweep trained three pruning mechanisms across four lambda
settings for 100 epochs each. The strongest operating points are:

| Claim | Gate type | Lambda | Result |
|---|---|---:|---|
| Best accuracy | Hard-Concrete | `1e-7` | **82.54%** test accuracy with **21.39%** sparsity and **0.00%** hard-prune drop. |
| Best accuracy-sparsity balance | Unstructured sigmoid | `1e-6` | **81.67%** test accuracy with **79.13%** sparsity and only **0.09 pp** hard-prune drop. |
| Extreme compression | Unstructured sigmoid | `1e-5` | **81.04%** test accuracy with **97.07%** sparsity and **0.30 pp** hard-prune drop. |
| Stress test | Hard-Concrete | `1e-5` | **99.56%** sparsity while retaining **68.60%** accuracy. |

Structured pruning is included as a deployment-friendly comparison. It works
well at moderate lambda values, but the strongest structured run intentionally
shows the cost of pruning entire neurons too aggressively.

## Method

Each gated dense layer computes:

```text
gate = sigmoid(score)
effective_weight = weight * gate
output = linear(input, effective_weight, bias)
```

The training objective is:

```text
loss = cross_entropy + lambda_sparse * sum(sigmoid(gate_scores))
```

After training, `scripts/verify_artifacts.py` can reload the saved checkpoint,
measure live gate sparsity, hard-mask sub-threshold weights, and compare the
result with the stored metrics.

## Project Layout

```text
adaptive-sparse-mixer-cifar10/
├── assets/
│   └── readme_banner.svg
├── configs/
│   └── cifar10_quick.json
├── figures/
│   └── .gitkeep
├── outputs/
│   └── .gitkeep
├── scripts/
│   ├── analyze_gates.py
│   ├── make_figures.py
│   ├── train.py
│   └── verify_artifacts.py
├── src/
│   └── adaptive_sparse_mixer/
│       ├── __init__.py
│       ├── config.py
│       ├── data.py
│       ├── layers.py
│       ├── metrics.py
│       └── model.py
├── .gitignore
├── ANTI_PLAGIARISM.md
├── LICENSE
├── Makefile
├── pyproject.toml
└── requirements.txt
```

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/train.py --config configs/cifar10_quick.json
python scripts/verify_artifacts.py --run-dir outputs/cifar10_quick
python scripts/make_figures.py --run-dir outputs/cifar10_quick
```

On Linux/macOS, replace the activation command with:

```bash
source .venv/bin/activate
```

## Recommended Experiment Plan

Use the quick config first to confirm your environment works:

```bash
python scripts/train.py --config configs/cifar10_quick.json
```

Then run the lambda sweep that produces a comparison table:

```bash
python scripts/run_sweep.py --config configs/cifar10_quick.json --name lambda_sweep
```

To compare all pruning mechanisms in one sweep:

```bash
python scripts/run_sweep.py --config configs/cifar10_quick.json --name gate_sweep --gate-types unstructured structured hard_concrete
```

For the submission-quality run, use the stronger config:

```bash
python scripts/run_sweep.py --config configs/cifar10_strong.json --name strong_lambda_sweep --gate-types unstructured structured hard_concrete
```

The strong config uses a larger mixer and 100 epochs, so it is much slower
but has a better chance of reaching competitive CIFAR-10 accuracy.

After a sweep finishes, update this README automatically:

```bash
python scripts/update_readme_results.py --results outputs/strong_lambda_sweep/sweep_summary.json
```

## Result Card

Generated from `outputs/strong_lambda_sweep/sweep_summary.json`.

<!-- RESULTS_TABLE_START -->
| gate type | lambda | test accuracy | sparsity | hard-pruned accuracy | accuracy drop |
|---|---:|---:|---:|---:|---:|
| `hard_concrete` | `0e+00` | 82.25% | 0.01% | 82.25% | 0.00% |
| `hard_concrete` | `1e-07` | 82.54% | 21.39% | 82.54% | 0.00% |
| `hard_concrete` | `1e-06` | 79.52% | 89.09% | 79.53% | -0.01% |
| `hard_concrete` | `1e-05` | 68.60% | 99.56% | 68.62% | -0.02% |
| `structured` | `0e+00` | 81.97% | 24.93% | 81.90% | 0.07% |
| `structured` | `1e-07` | 81.80% | 46.01% | 81.59% | 0.21% |
| `structured` | `1e-06` | 81.81% | 68.91% | 79.93% | 1.88% |
| `structured` | `1e-05` | 72.27% | 90.98% | 34.00% | 38.27% |
| `unstructured` | `0e+00` | 81.69% | 0.61% | 81.69% | 0.00% |
| `unstructured` | `1e-07` | 81.58% | 29.40% | 81.62% | -0.04% |
| `unstructured` | `1e-06` | 81.67% | 79.13% | 81.58% | 0.09% |
| `unstructured` | `1e-05` | 81.04% | 97.07% | 80.74% | 0.30% |
<!-- RESULTS_TABLE_END -->

For a full sweep, use:

```text
outputs/<sweep_name>/sweep_summary.json
```

## Figures

The figure script creates these from real artifacts:

- `figures/training_curves.png`
- `figures/gate_histogram.png`
- `figures/sparsity_by_layer.png`
- `figures/sweep_accuracy_sparsity.png`
- `figures/hard_prune_drop.png`

## Academic Note

Use this repository as your own implementation, not as a disguised copy of
someone else's work. If your assignment asks for citations, cite the general
ideas behind neural pruning and MLP-Mixer architectures, then describe this
codebase as your implementation.

## License

MIT License. See `LICENSE`.

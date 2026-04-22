# Self-Pruning Neural Network Report

## Summary

This project implements a feed-forward CIFAR-10 classifier using a custom
`PrunableLinear` layer. Each dense weight has a learnable sigmoid gate, and the
training objective adds an L1 penalty on those gates so the network learns to
remove unimportant connections during training.

## Why L1 on Sigmoid Gates Encourages Sparsity

For each layer, the effective weight is:

```text
W_eff = W * sigmoid(gate_scores)
```

The total training loss is:

```text
L = cross_entropy + lambda * sum(sigmoid(gate_scores))
```

The sigmoid gate is always positive, so the L1 term creates a consistent
downward pressure on every gate score. Gates attached to useful weights receive
classification gradients that push back, while gates attached to less useful
weights are dominated by the sparsity term and move toward zero. This produces
a bimodal gate distribution: many gates near zero and a smaller group of
surviving gates away from zero.

## Results

The table below reports the required unstructured `PrunableLinear` sweep.
Sparsity is measured as the percentage of sigmoid gates below the pruning
threshold `0.01`.

| Lambda | Test Accuracy | Sparsity Level (%) |
|---:|---:|---:|
| `0` | 81.69% | 0.61% |
| `1e-7` | 81.58% | 29.40% |
| `1e-6` | 81.67% | 79.13% |
| `1e-5` | 81.04% | 97.07% |

The best accuracy-sparsity trade-off is `lambda = 1e-6`: it keeps **81.67%**
test accuracy while pruning **79.13%** of gated weights. Hard-pruning those
weights gives **81.58%** accuracy, only a **0.09 percentage-point** drop, which
shows that the learned gates correspond to removable connections.

## Gate Distribution

The final gate distribution for the best trade-off model
(`lambda = 1e-6`) is shown below. A successful pruning run should show a large
spike near zero and a smaller cluster of surviving gate values.

![Final gate distribution](figures/gate_histogram.png)

## Analysis of Lambda Trade-off

Increasing `lambda` increases sparsity. With `lambda = 1e-7`, the model prunes
about 29% of gates with almost no accuracy change. With `lambda = 1e-6`, the
model reaches the strongest balance: almost the same accuracy as the baseline
while pruning about 79% of weights. With `lambda = 1e-5`, sparsity becomes
extreme at 97%, and accuracy remains above 81%, but the hard-prune accuracy
drop is slightly larger.

This demonstrates the expected accuracy-compression trade-off: low lambda
preserves accuracy, medium lambda gives the best balance, and high lambda
maximizes compression.

## Reproducibility

Run the single-file submission script:

```bash
python self_pruning_submission.py --epochs 100 --lambda-sparse 1e-6 --run-name lambda_1e-6
```

The script saves:

- `summary.json`
- `history.json`
- `best_model.pt`
- `gate_distribution.png`

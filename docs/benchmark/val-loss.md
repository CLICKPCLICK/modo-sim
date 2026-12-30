# Validation loss as a proxy for evaluator quality

Model authors usually keep the world-model checkpoint with the lowest validation loss. This page asks whether that choice also gives the better policy evaluator. `benchmarks/val_loss_vs_fidelity.py` compares, for the twelve world models of the expert-data dose study, their held-out prediction error (open-loop T-block position error on held-out random-interaction episodes, Kaggle runs 9, 20 and 24) with their Fidelity scores on the same pool (matched protocol, 30 start states, 10 policies, run 29). It reads committed result files only (issue #457).

```
python benchmarks/val_loss_vs_fidelity.py          # writes the JSON and the table below
python benchmarks/val_loss_vs_fidelity.py --check  # fails if either is out of date
```

<!-- val-loss -->
| Horizon (steps) | Spearman with physics | MMRV | Mean abs gap |
| --- | --- | --- | --- |
| 1 | +0.53 [-0.13, +0.88] | +0.37 [-0.35, +0.84] | +0.03 [-0.52, +0.55] |
| 5 | +0.24 [-0.46, +0.81] | +0.16 [-0.60, +0.79] | -0.01 [-0.62, +0.61] |
| 10 | +0.33 [-0.34, +0.88] | +0.32 [-0.42, +0.82] | +0.13 [-0.56, +0.71] |
| 25 | +0.24 [-0.41, +0.72] | +0.15 [-0.51, +0.66] | +0.10 [-0.51, +0.64] |
| 50 | +0.32 [-0.33, +0.82] | +0.33 [-0.37, +0.80] | +0.03 [-0.67, +0.61] |

Finding: every interval contains zero, so on these models a lower validation error does not reliably mean a better evaluator.

12 world models. Values: rank correlation between validation error and the metric, signed so that positive means lower validation error goes with a better evaluator; 95% bootstrap interval over models in brackets.

Inside an expert share, picking the seed with the lowest 10-step validation error picked the seed with the best Spearman in 3 of 4 shares (30%, 40%, 60%, 80%); in 2 of them the best Spearman was shared by two seeds.
<!-- /val-loss -->

Limits: twelve models from one family (the same architecture, different shares of expert data and seeds), one task, and validation episodes from random interaction only. The expert share changes both numbers at once, so the correlation across shares is not a controlled test of the proxy; the within-share line is closer to how a checkpoint is picked in practice, but it has only two or three seeds per share.

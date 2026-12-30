# Meta-evaluator

No single cheap signal may rank policies best. `benchmarks/meta_evaluator.py` takes every signal of the [rollout-free baselines table](baselines.md) and the headline world model, and asks whether a combination ranks the mixed pool better than each signal alone (`modo_sim/bench/meta_eval.py`):

- **Rank average**: each policy's mean rank over all signals. It needs no physics at all.
- **Ridge stacker, leave one policy out**: a ridge regression from the standardised signals to the physics score. Each policy is predicted by a regression fitted on the other policies only, so its own physics outcome never enters its own prediction. It does use the physics outcomes of the other policies, so it is a few-labels evaluator, not a rollout-free one.

Every signal is oriented so that higher is better and averaged over its replicates (the world model over its three training seeds). Intervals come from resampling the start states, the same draw for physics and for the world model; every combination is refitted on each resample.

```bash
python benchmarks/meta_evaluator.py          # writes the JSON and the table below
python benchmarks/meta_evaluator.py --check  # fails if either is out of date
```

<!-- meta-evaluator -->
| Approach | Kind | Spearman | Core Spearman | MMRV |
| --- | --- | --- | --- | --- |
| world model (headline, large, 20% expert data) | world model | 0.92 [0.83, 0.99] | 0.83 [0.69, 0.98] | 0.01 [0.00, 0.03] |
| FQE, gamma 0.95 | signal alone | 0.54 [0.50, 0.70] | 0.12 [0.05, 0.43] | 0.11 [0.09, 0.13] |
| FQE, gamma 0.98 | signal alone | 0.50 [0.38, 0.61] | 0.05 [-0.19, 0.26] | 0.13 [0.11, 0.15] |
| world-model replay error, 10 steps | signal alone | -0.42 [-0.52, -0.35] | 0.14 [-0.05, 0.29] | 0.70 [0.67, 0.73] |
| policy action error | signal alone | 0.48 [0.43, 0.66] | 0.17 [0.07, 0.45] | 0.28 [0.26, 0.30] |
| direct success predictor, policy left out | signal alone | 0.56 [0.45, 0.61] | 0.17 [-0.05, 0.26] | 0.24 [0.20, 0.29] |
| direct success predictor | signal alone | 0.93 [0.81, 0.93] | 0.86 [0.62, 0.86] | 0.10 [0.08, 0.13] |
| doubly robust, gamma 0.95 | signal alone | 0.52 [0.48, 0.67] | 0.12 [0.05, 0.43] | 0.19 [0.17, 0.21] |
| per-decision importance sampling, gamma 0.95 | signal alone | -0.05 [-0.19, -0.05] | 0.30 [0.05, 0.30] | 0.69 [0.66, 0.72] |
| weighted per-decision importance sampling, gamma 0.95 | signal alone | -0.16 [-0.34, -0.16] | 0.08 [-0.25, 0.08] | 0.69 [0.66, 0.72] |
| doubly robust, gamma 0.98 | signal alone | 0.50 [0.38, 0.61] | 0.05 [-0.19, 0.26] | 0.13 [0.11, 0.15] |
| per-decision importance sampling, gamma 0.98 | signal alone | -0.05 [-0.19, -0.05] | 0.30 [0.05, 0.30] | 0.69 [0.66, 0.72] |
| weighted per-decision importance sampling, gamma 0.98 | signal alone | -0.16 [-0.34, -0.16] | 0.08 [-0.25, 0.08] | 0.69 [0.66, 0.72] |
| world-model action error, 1 step (training seeds) | signal alone | -0.13 [-0.16, -0.03] | 0.48 [0.40, 0.67] | 0.69 [0.66, 0.72] |
| rank average of all signals | combination | 0.86 [0.77, 0.89] | 0.86 [0.71, 0.93] | 0.17 [0.15, 0.23] |
| ridge stacker, leave one policy out | combination | 0.24 [0.09, 0.38] | 0.57 [0.29, 0.81] | 0.62 [0.54, 0.64] |

10 policies, 80 start states; 95% intervals from 1000 start-state resamples. MMRV: lower is better.
<!-- /meta-evaluator -->

With ten policies, a leave-one-policy-out regression fits on nine points; read the stacker's row as a check of whether combining helps at all, not as a tuned evaluator.

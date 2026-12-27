# Rollout-free baselines

A world model earns its cost only if it ranks policies better than signals that need no rollouts at all. This page puts the headline world model next to such signals on the same policy pool and the same physics truth.

The table is written by `python benchmarks/baselines_table.py` from committed result files only (no new rollouts or training); `python benchmarks/baselines_table.py --check` fails when it is out of date. The numbers behind it are in `research/results/analysis/baselines_table.json`.

## How to read it

- **Physics truth** is the per-start-state final coverage of the mixed Push-T pool on the locked test start states, Protocol 1.0, as stored in the three headline result files. All rows are scored against this one truth.
- **Spearman** and **Kendall tau-b**: higher is better. **MMRV**: lower is better. "Core" leaves out `random` and `hold`, which any signal ranks easily.
- **Replicates** are world-model training seeds, FQE training seeds, or one run. The point value is the mean over replicates. The interval is a two-level bootstrap: replicates with replacement, then start states with replacement, the same draw for every policy.
- The JSON also keeps `metric_of_replicate_mean`: the metric of the score averaged over replicates first. `benchmarks/fqe_baseline.py` reports that one as its "mean estimate"; it is usually higher than the mean over replicates and is not used in the table.
- For a rollout-free signal the score itself does not depend on the start states, so its interval reflects the physics side and its replicates only. The world model's interval also moves with its own imagined scores.

<!-- baselines-table -->
Physics truth: `ModoPushT-v0`, Protocol 1.0, 80 test start states from seed 900000, 10 policies (8 in the core pool). Point value: mean over replicates; brackets: 95% two-level bootstrap interval (2000 resamples). MMRV: lower is better.

| Signal | Needs rollouts | Replicates | Spearman (all) | Spearman (core) | Kendall tau-b (core) | MMRV (core) | Source |
| --- | --- | --- | --- | --- | --- | --- | --- |
| world model (headline, large, 20% expert data) | yes | 3 | 0.92 [0.83, 0.98] | 0.84 [0.69, 0.98] | 0.74 [0.55, 0.93] | 0.01 [0.00, 0.04] | `push_t/fidelity_wm_big_mix20_s0_mixed_80seeds_p10_test_kaggle_run88b.json`, `push_t/fidelity_wm_big_mix20_s1_mixed_80seeds_p10_test_kaggle_run88c.json`, `push_t/fidelity_wm_big_mix20_s2_mixed_80seeds_p10_test_kaggle_run88d.json` |
| FQE, gamma 0.95 | no | 5 | 0.34 [0.15, 0.57] | 0.09 [-0.11, 0.44] | 0.04 [-0.11, 0.34] | 0.18 [0.13, 0.23] | `push_t/fqe_baseline_mixed_g095_5seeds_kaggle_run89a.json` |
| FQE, gamma 0.98 | no | 5 | 0.45 [0.25, 0.63] | 0.18 [-0.10, 0.46] | 0.13 [-0.04, 0.36] | 0.17 [0.13, 0.22] | `push_t/fqe_baseline_mixed_g098_5seeds_kaggle_run89a.json` |
| policy action error | no | 1 | 0.48 [0.43, 0.68] | 0.17 [0.07, 0.50] | 0.29 [0.07, 0.43] | 0.14 [0.11, 0.16] | `push_t/offline_mixed_ranking_heldout700000.json` |

Not in the table:

- policy validation loss: denoising loss exists only for Diffusion Policy checkpoints (10 GPU-pool checkpoints); the scripted planner, random and hold have no such loss, so it cannot rank the mixed pool.
- world-model validation loss on each policy's data: needs new world-model evaluations on each policy's transitions; added as a baseline_scores file.
<!-- /baselines-table -->

## Limits

- Fitted Q evaluation scores each policy by Q at its own set of start states (see its row's source file), not at the test start states; only its ranking is compared.
- The policy action error compares each policy's first action with an expert's action, so it favours policies that imitate that expert. It says nothing about policies that succeed in a different way.
- One task (Push-T) and one pool of ten policies. A baseline that matches the world model here may not on other pools or tasks.

## Adding a baseline

A new signal adds a row by committing one result file whose top level is:

```json
{"kind": "baseline_scores",
 "signal": "short name of the signal",
 "description": "one line: what the score is and how it was computed",
 "higher_is_better": true,
 "replicates": [{"<policy>": 0.5}]}
```

`replicates` holds one dictionary per training seed or repeat, and each must score every policy of the pool with a finite number. Add provenance fields (command, commit, data, seeds) next to these. Then rerun `python benchmarks/baselines_table.py`.

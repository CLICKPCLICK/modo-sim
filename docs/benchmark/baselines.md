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

| Signal | Closed-loop rollouts | Replicates | Spearman (all) | Spearman (core) | Kendall tau-b (core) | MMRV (core) | Source |
| --- | --- | --- | --- | --- | --- | --- | --- |
| world model (headline, large, 20% expert data) | yes | 3 | 0.92 [0.83, 0.98] | 0.84 [0.69, 0.98] | 0.74 [0.55, 0.93] | 0.01 [0.00, 0.04] | `push_t/fidelity_wm_big_mix20_s0_mixed_80seeds_p10_test_kaggle_run88b.json`, `push_t/fidelity_wm_big_mix20_s1_mixed_80seeds_p10_test_kaggle_run88c.json`, `push_t/fidelity_wm_big_mix20_s2_mixed_80seeds_p10_test_kaggle_run88d.json` |
| FQE, gamma 0.95 | no | 5 | 0.34 [0.15, 0.57] | 0.09 [-0.11, 0.44] | 0.04 [-0.11, 0.34] | 0.18 [0.13, 0.23] | `push_t/fqe_baseline_mixed_g095_5seeds_kaggle_run89a.json` |
| FQE, gamma 0.98 | no | 5 | 0.45 [0.25, 0.63] | 0.18 [-0.10, 0.46] | 0.13 [-0.04, 0.36] | 0.17 [0.13, 0.22] | `push_t/fqe_baseline_mixed_g098_5seeds_kaggle_run89a.json` |
| world-model replay error, 10 steps | no | 3 | -0.45 [-0.58, -0.37] | 0.06 [-0.18, 0.24] | 0.07 [-0.12, 0.26] | 0.30 [0.26, 0.35] | `push_t/fidelity_wm_big_mix20_s0_mixed_80seeds_p10_test_kaggle_run88b.json`, `push_t/fidelity_wm_big_mix20_s1_mixed_80seeds_p10_test_kaggle_run88c.json`, `push_t/fidelity_wm_big_mix20_s2_mixed_80seeds_p10_test_kaggle_run88d.json` |
| policy action error | no | 1 | 0.48 [0.43, 0.68] | 0.17 [0.07, 0.50] | 0.29 [0.07, 0.43] | 0.14 [0.11, 0.16] | `push_t/offline_mixed_ranking_heldout700000.json` |
| direct success predictor, policy left out | no | 1 | 0.65 [0.53, 0.66] | 0.43 [0.19, 0.45] | 0.36 [0.14, 0.43] | 0.21 [0.18, 0.25] | `push_t/direct_success_predictor_lopo_mixed_100seeds_kaggle_run101c.json` |
| direct success predictor | no | 1 | 0.95 [0.85, 0.96] | 0.90 [0.71, 0.93] | 0.79 [0.50, 0.86] | 0.08 [0.06, 0.11] | `push_t/direct_success_predictor_mixed_100seeds_kaggle_run101c.json` |
| doubly robust, gamma 0.95 | no | 5 | 0.33 [0.13, 0.59] | 0.11 [-0.11, 0.50] | 0.06 [-0.11, 0.37] | 0.17 [0.12, 0.23] | `push_t/ope_mixed_g095_5seeds_dr_kaggle_run103a.json` |
| per-decision importance sampling, gamma 0.95 | no | 1 | -0.05 [-0.19, -0.05] | 0.30 [0.05, 0.30] | 0.27 [0.00, 0.27] | 0.25 [0.21, 0.30] | `push_t/ope_mixed_g095_5seeds_pdis_kaggle_run103a.json` |
| weighted per-decision importance sampling, gamma 0.95 | no | 1 | -0.16 [-0.34, -0.16] | 0.08 [-0.25, 0.08] | 0.09 [-0.18, 0.09] | 0.31 [0.26, 0.36] | `push_t/ope_mixed_g095_5seeds_wpdis_kaggle_run103a.json` |
| doubly robust, gamma 0.98 | no | 5 | 0.44 [0.18, 0.66] | 0.20 [-0.09, 0.48] | 0.14 [-0.03, 0.37] | 0.17 [0.12, 0.22] | `push_t/ope_mixed_g098_5seeds_dr_kaggle_run103b.json` |
| per-decision importance sampling, gamma 0.98 | no | 1 | -0.05 [-0.19, -0.05] | 0.30 [0.05, 0.30] | 0.27 [0.00, 0.27] | 0.25 [0.21, 0.30] | `push_t/ope_mixed_g098_5seeds_pdis_kaggle_run103b.json` |
| weighted per-decision importance sampling, gamma 0.98 | no | 1 | -0.16 [-0.34, -0.16] | 0.08 [-0.25, 0.08] | 0.09 [-0.18, 0.09] | 0.31 [0.26, 0.36] | `push_t/ope_mixed_g098_5seeds_wpdis_kaggle_run103b.json` |
| world-model action error, 1 step (training seeds) | no | 3 | -0.18 [-0.31, -0.01] | 0.42 [0.33, 0.66] | 0.33 [0.21, 0.55] | 0.11 [0.07, 0.15] | `push_t/wm_action_error_k1_big_mix20_s012_kaggle_run102b.json` |

Episode verdicts: an episode passes at final coverage 0.95 (world model: imagined coverage; a classifier: predicted probability at least its threshold), over every policy and start state of the pool. Kappa: Cohen's kappa against physics; it is 0 when a signal gives the same verdict on every episode.

| Signal | Kappa | Agreement | False-pass rate | False-fail rate |
| --- | --- | --- | --- | --- |
| world model (headline, large, 20% expert data) | 0.23 [0.15, 0.32] | 0.83 [0.80, 0.86] | 0.10 [0.08, 0.13] | 0.65 [0.56, 0.73] |
| direct success predictor, policy left out | 0.03 [-0.01, 0.08] | 0.88 [0.86, 0.91] | 0.01 [0.00, 0.01] | 0.98 [0.94, 1.00] |
| direct success predictor | 0.29 [0.19, 0.39] | 0.90 [0.87, 0.92] | 0.02 [0.01, 0.03] | 0.77 [0.69, 0.85] |

Not in the table:

- policy validation loss: denoising loss exists only for Diffusion Policy checkpoints (10 GPU-pool checkpoints); the scripted planner, random and hold have no such loss, so it cannot rank the mixed pool.
- world-model validation loss on each policy's data: needs new world-model evaluations on each policy's transitions; it can be added as a baseline_scores file.
- direct success predictor, policy left out (30 episodes per policy): budget ablation: the table uses the 100-episode fit (push_t/direct_success_predictor_lopo_mixed_100seeds_kaggle_run101c.json).
- direct success predictor, policy left out (10 episodes per policy): budget ablation: the table uses the 100-episode fit (push_t/direct_success_predictor_lopo_mixed_100seeds_kaggle_run101c.json).
- direct success predictor (30 episodes per policy): budget ablation: the table uses the 100-episode fit (push_t/direct_success_predictor_mixed_100seeds_kaggle_run101c.json).
- direct success predictor (10 episodes per policy): budget ablation: the table uses the 100-episode fit (push_t/direct_success_predictor_mixed_100seeds_kaggle_run101c.json).
<!-- /baselines-table -->

## World-model action error

A world model can be judged on each policy's own data without ever letting the policy act inside it: give the model a short window of a real physics episode and the action the policy really executed next, and measure how far the predicted pose lands from the real one (`modo_sim/bench/action_error.py`). It uses only `reset_batch` and `step_batch`, so any model behind the world-model API can be scored, image models included.

Two versions:

- **Stored replay error** (a row in the table above): every Fidelity result file keeps the block error 10, 50 and 100 steps after the hand-over when the model replays the policy's executed physics actions open-loop. The table uses the 10-step value, the shortest one stored, from the three headline files. It is measured on the same start states as the physics truth.
- **One-step error on training seeds** (`benchmarks/wm_action_error.py`): each policy runs in MuJoCo from seeds below the benchmark's start states (default 100000 on), and the model predicts `k` steps (default 1) from every window of those episodes. The output is a `baseline_scores` file. Once it is committed, it is a row here.

What it does not show: the error mixes model quality with how much each policy moves the block. A policy that leaves the block still (`hold`, often `random`) gives the model almost nothing to get wrong, so a low error does not mean a good policy. The table tests the signal with a fixed direction (lower error ranks higher) chosen before looking at the results. A negative Spearman means the error tracks block motion more than success.

## Direct success predictor

The cheapest possible judge never simulates anything: it predicts from the start state and the name of the policy whether the episode will pass (`modo_sim/bench/direct_predictor.py`). It is a logistic regression on seven start-state features (pusher and block pose, coverage at reset), a six-number policy descriptor (family, Diffusion Policy training progress, planner noise) and their products, fitted on physics outcomes of training seeds only. It refuses any outcome from the dev, out-of-distribution or test start states; of the evaluation start states it reads only the reset state.

`benchmarks/direct_success_predictor.py` runs the pool in MuJoCo on training seeds (100 per policy from 120000 by default), fits the classifier and writes two `baseline_scores` files: one model fitted on every policy, and leave-one-policy-out, where each policy is predicted by a model that never saw it. In leave-one-policy-out, `random` and `hold` are families with one member, so their prediction uses no family term at all. Each file keeps the probability for every test start state, so it also gets a row in the episode-verdicts table (pass when the probability is at least 0.5). Once the files are committed, they are rows here.

```bash
python benchmarks/direct_success_predictor.py \
    --out research/results/push_t/direct_success_predictor_mixed_100seeds.json \
    --out-lopo research/results/push_t/direct_success_predictor_lopo_mixed_100seeds.json
python benchmarks/baselines_table.py
```

What it does not show: a classifier that matches the world model on this pool may still fail on a policy whose descriptor says nothing useful about it (a new family). The leave-one-policy-out row measures that for the families in the pool.

## Importance sampling and doubly robust

Fitted Q evaluation is one member of the standard off-policy evaluation family. `benchmarks/ope_baselines.py` adds the other two on the same logged data (20 random and 20 expert episodes on training seeds) with the estimators of `modo_sim/bench/ope.py`:

- **Per-decision importance sampling (PDIS)**: the reward at each step weighted by the product of the target-to-behaviour probability ratios up to that step.
- **Weighted PDIS**: the same weights normalised over the episodes at each step; biased, but much less noisy.
- **Doubly robust (DR)**: FQE's value at the start states plus the importance-weighted temporal-difference errors of the FQE fit along the logged episodes (Jiang and Li, 2016). One DR estimate per FQE seed.

All three are on FQE's scale (discounted mean coverage), so only rankings are compared with physics.

Which policies qualify, and why. Importance sampling needs the probability of each logged action under the policy being scored, in closed form:

| Policy | Qualifies | Why |
| --- | --- | --- |
| `random` | yes | the same mechanism as the random behaviour: every ratio on the random episodes is 1 |
| `expert_eps0.25`, `expert_eps0.5` | partly | a known mixture: the expert's action with probability 1 - eps, a uniform random delta with probability eps. Only stretches that are all noise (covered by the random episodes) or all expert actions (covered by the expert episodes) carry weight, so the estimate is biased low |
| `expert_eps0`, `hold` | partly | deterministic: weight only where its action equals the logged expert action. The expert planned from scratch at a logged state reproduces the logged action on only part of the steps, so these weights die out within a few steps |
| Diffusion Policy checkpoints | no | actions come from a diffusion sampler whose density has no closed form, so they get no weight: PDIS is 0, weighted PDIS is undefined and written as 0, DR equals FQE |

The report (`--out`) records, for every policy, how many episodes still carry weight and the effective sample size at steps 0, 9, 49 and the last step, so a reader can see where an estimate rests on almost nothing.

```bash
python benchmarks/ope_baselines.py --gamma 0.95 --fqe-seeds 5 --out ope_baselines_mixed_g095.json \
    --scores-prefix research/results/push_t/ope_mixed_g095_5seeds
python benchmarks/baselines_table.py
```

This writes three `baseline_scores` files (`_pdis`, `_wpdis`, `_dr`); once committed, they are rows of the table.

## Episode verdicts

A ranking can be right while single episodes are judged wrongly. The second table scores pass and fail verdicts on every (policy, start state) episode against physics, for every row that predicts episodes: the world model (imagined final coverage at least 0.95) and any `baseline_scores` file with `per_start_state` values. Signals that only score whole policies (fitted Q evaluation, errors) have no verdicts. Intervals use the same two-level bootstrap as the ranking table.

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

`replicates` holds one dictionary per training seed or repeat, and each must score every policy of the pool with a finite number. A signal that predicts single episodes can also add `"per_start_state": {"<policy>": [one value per start state]}`, `"pass_threshold"` (an episode passes at or above it, or at or below it when lower is better) and `"start_states": {"env_id": ..., "first_seed": ..., "n": ...}`, which must match the physics truth; it then gets a verdicts row. Add provenance fields (command, commit, data, seeds) next to these. Then rerun `python benchmarks/baselines_table.py`.

# Metric definitions

Every number in a Fidelity Benchmark result file comes from the functions below. The code is the definition: ranking metrics are in [`modo_sim/bench/metrics.py`](https://github.com/CLICKPCLICK/modo-sim/blob/main/modo_sim/bench/metrics.py), episode verdicts in [`modo_sim/bench/verdicts.py`](https://github.com/CLICKPCLICK/modo-sim/blob/main/modo_sim/bench/verdicts.py) and the bootstrap intervals in `bootstrap_ci` of [`modo_sim/bench/fidelity.py`](https://github.com/CLICKPCLICK/modo-sim/blob/main/modo_sim/bench/fidelity.py). `tests/test_metric_definitions.py` recomputes every formula on this page independently (Spearman and Kendall also with SciPy) and checks that it equals the code.

## Notation

There are $n$ policies. For policy $i$, $g_i$ is its **true score**: the mean final coverage over the start states in MuJoCo. $w_i$ is its **imagined score**: the same mean when the policy runs closed-loop inside the world model. Coverage is the share of the target T covered by the block, from 0 to 1.

## Ranking metrics (one value per result)

These compare the vectors $g$ and $w$. They appear in `summary` (all policies) and in `summary.core` (without the trivial `random` and `hold` policies, `TRIVIAL_POLICIES`). Every one is NaN when it is undefined, for example when one side gives every policy the same score.

**Spearman rank correlation** (`spearman`, 1 is perfect). Replace $g$ and $w$ by their ranks, tied values getting the average of their ranks (as `scipy.stats.rankdata`), and take the Pearson correlation of the two rank vectors:

```math
\rho = \frac{\sum_i (r^g_i - \bar r^g)(r^w_i - \bar r^w)}{\sqrt{\sum_i (r^g_i - \bar r^g)^2}\,\sqrt{\sum_i (r^w_i - \bar r^w)^2}}
```

**Kendall's tau-b** (`kendall_tau_b`, 1 is perfect), tie-corrected as `scipy.stats.kendalltau`. Over all pairs $i<j$, a pair is concordant ($C$) when $g$ and $w$ order it the same way and discordant ($D$) when they order it oppositely; $T_g$ and $T_w$ count pairs tied only in $g$ or only in $w$:

```math
\tau_b = \frac{C - D}{\sqrt{(C + D + T_g)\,(C + D + T_w)}}
```

**Pairwise agreement** (`pairwise_agreement`, 1 is perfect): the share of policy pairs that the world model orders like physics. Pairs whose true scores differ by at most a tolerance `tol` (0 by default) are left out, so near-ties do not count either way:

```math
\mathrm{PA} = \frac{\#\{\,i<j : |g_i - g_j| > \text{tol},\ \operatorname{sign}(w_i - w_j) = \operatorname{sign}(g_i - g_j)\,\}}{\#\{\,i<j : |g_i - g_j| > \text{tol}\,\}}
```

**MMRV, mean maximum rank violation** (`mmrv`, 0 is perfect; as in SIMPLER, Li et al. 2024). For each policy, find the largest true-score gap to any policy that the world model orders the wrong way round, and average:

```math
\mathrm{MMRV} = \frac{1}{n}\sum_{i=1}^{n} \max_{j:\ \mathbb{1}[w_i < w_j] \neq \mathbb{1}[g_i < g_j]} |g_i - g_j|
```

with the maximum over an empty set taken as 0. Two policies with equal true scores never form a violation (their gap is 0). Two policies with equal imagined scores but different true scores count as a violation for the truly worse one, because the model did not separate them. This is why the frozen world, which gives every policy the same score, gets a large MMRV. The rule has not changed since protocol v0.1, so stored values stay comparable.

`summary` also reports `pairwise_agreement_tol0.02`, the same with a tolerance of 0.02 coverage, and `pearson`, the Pearson correlation of $g$ and $w$ themselves (not their ranks).

**Mean absolute gap** (`mean_abs_gap`): $\frac{1}{n}\sum_i |g_i - w_i|$, how far the imagined scores are from the true ones in coverage units.

### In SIMPLER units (`benchmarks/simpler_table.py`)

Real-vs-sim evaluation papers (SIMPLER, Li et al. 2024) compare per-policy success rates, not mean coverages. `modo_sim.bench.metrics.simpler_metrics` reports Modo's ranking fidelity the same way, so the numbers can sit next to theirs. Write $s^g_i$ for policy $i$'s true success rate, the share of its start states where physics ends with final coverage at least the task's threshold (0.95 for Push-T), and $s^w_i$ for the world model's. Spearman, Kendall tau-b, Pearson and MMRV are then the definitions above, computed on $s^g$ and $s^w$ instead of $g$ and $w$. The only new metric is the **success-rate mean absolute error** (`success_rate_mae`, 0 is perfect): $\frac{1}{n}\sum_i |s^g_i - s^w_i|$.

These are not stored in result files. `python benchmarks/simpler_table.py RESULT.json [...]` computes them from any Fidelity results with per-start-state coverages and prints one table; `--exclude-trivial` leaves out random and hold.

## Physics-episode equivalent (`summary.core.physics_episode_equivalent`, leaderboard column "PEE")

Spearman depends on how spread out the pool's true scores are, so its value alone does not say what a ranking is worth. The **physics-episode equivalent** (`physics_episode_equivalent`) answers that in episodes: the number of physics episodes per policy whose ranking matches the world model's. It is computed on the core pool from the per-start-state scores. In each of 300 repetitions the start states are split into two random halves A and B; the truth is each policy's mean physics score on A. The world model's ranking uses all of B, and a physics ranking uses $k$ start states drawn from B. The PEE is the smallest $k$ whose average Spearman to the truth reaches the world model's. "$>N$" means the world model beats every physics subset up to $N$, half the start states. A world model whose errors are bias rather than noise gets a small PEE however many imagined episodes it runs.

The leaderboard shows each row's PEE next to Spearman, and the physics oracle's PEE on the same pool as reference ("Oracle PEE"); rows with several dynamics seeds list one value per seed. Each value comes with its 95% interval in brackets (`pee_ci95`, start states resampled with replacement); a bound written "$>N$" lies beyond half the start states, where the curve does not cross, so it is censored rather than measured. Values are read from `research/results/analysis/physics_episode_equivalent.json` (made by `benchmarks/physics_episode_equivalent.py`) or, for newer files, from the file's `summary.core`. A dash means the result file has no per-start-state scores.

### The PEE in plain words, with a worked example

Imagine you could run each policy in real physics only a few times. With 1 episode per policy your ranking would often be wrong; with 10 it would usually be right. The PEE asks: **how many physics episodes per policy would give a ranking as good as the world model's?** A PEE of 1 means the world model's ranking is worth about one physics episode per policy; "$>10$" means it beats every physics ranking up to 10 episodes.

A made-up example with 3 policies whose true mean coverage is 0.8, 0.6 and 0.4, and 20 start states. Each single physics episode is noisy (standard deviation 0.25), so one episode per policy often swaps two policies. Two world models are scored on the same 20 start states:

| | Policy 1 | Policy 2 | Policy 3 | Spearman to the truth (average) | PEE |
| --- | --- | --- | --- | --- | --- |
| Physics, mean of the 20 episodes | 0.81 | 0.58 | 0.36 | | |
| Model A: close to physics on every episode (error 0.05) | 0.80 | 0.58 | 0.36 | 1.00 | $>10$ |
| Model B: confident but biased (scores policy 2 above policy 1) | 0.54 | 0.61 | 0.46 | 0.50 | 1 |

A physics ranking from $k$ episodes per policy reaches an average Spearman of 0.73 with 1 episode, 0.83 with 2, 0.90 with 3, 0.97 with 5 and 1.00 with 10. Model A beats all of them, so its PEE is above 10, half the start states. Model B stays at 0.50 however many imagined episodes it runs, because its error is bias, not noise; one physics episode per policy already does better, so its PEE is 1. This is why the leaderboard shows the PEE next to Spearman: it says what a ranking is worth in physics episodes, and it exposes a model whose error more imagined episodes cannot remove.

The numbers come from `physics_episode_equivalent` (300 repetitions, seed 0) on the data that `tests/test_pee_worked_example.py` builds and checks.

## Episode verdicts (`summary.verdicts`)

Ranking metrics compare means, where errors in opposite directions cancel. Verdicts compare every (policy, start state) episode on its own. An episode **passes** when its final coverage is at least 0.95 (`SUCCESS_COVERAGE`, the environment's success rule); pick-and-place uses its success flag. With physics first, each episode is one of:

| | World model passes | World model fails |
| --- | --- | --- |
| **Physics passes** | both pass ($TP$) | false fail ($FN$) |
| **Physics fails** | false pass ($FP$) | both fail ($TN$) |

With $N = TP + TN + FP + FN$, physics pass rate $p_g = (TP + FN)/N$ and world-model pass rate $p_w = (TP + FP)/N$:

```math
p_o = \frac{TP + TN}{N}, \qquad p_e = p_g\,p_w + (1 - p_g)(1 - p_w), \qquad \kappa = \frac{p_o - p_e}{1 - p_e}
```

- `agreement` is $p_o$ and `chance_agreement` is $p_e$, the agreement expected from the two pass rates alone.
- `kappa` is Cohen's kappa: 1 is perfect, 0 is chance level. It is `null` when $p_e = 1$ (both sides call every episode the same).
- `false_pass_rate` $= FP/(FP + TN)$: of the episodes that fail in physics, the share the world model passes.
- `false_fail_rate` $= FN/(FN + TP)$: of the episodes that pass in physics, the share the world model fails.
- `pass_rate_bias` $= p_w - p_g$; positive means the world model is optimistic.
- `balanced_accuracy` $= 1 - \tfrac{1}{2}(\text{false\_pass\_rate} + \text{false\_fail\_rate})$ and `mcc` is the Matthews correlation of the same table.
- `auroc`: how well the imagined final coverage separates physics passes from fails, ties counted as half.
- `deployment_regret`: pick the policy with the best imagined score (a tie is broken against the model, towards the truly worse policy); the regret is the best true score minus that policy's true score.
- `per_policy` repeats agreement and the two rates for each policy.

A rate with nothing to count (for example false passes when physics never fails) is `null`, not 0.

- `ci95` (new results): 95% intervals for `kappa`, `mcc`, `balanced_accuracy`, `false_fail_rate` and `false_pass_rate`. Start states are resampled with replacement 1000 times (seed 0), and every policy's episode on a drawn start state stays with it, because the episodes of one start state share its layout and are not independent. Resamples where a metric is undefined are left out and counted in `n_dropped`.
- `weak` is true when kappa is below 0.6 (`WEAK_KAPPA` in `modo_sim/bench/verdicts.py`) or undefined. `modo-eval` then prints a warning: use the model to rank policies, not to judge whether a single episode passes. The threshold is a reporting convention (roughly where kappa is commonly read as substantial agreement), not a validated operating point; no Push-T world model on the locked test states is above it (kappa 0.18 to 0.28).

### Success-ever verdict (`summary.verdicts_ever`, optional)

The benchmark's verdict uses final coverage. Some physics episodes reach the target and are then nudged away; the final-coverage verdict counts them as failures. `modo-eval --verdict ever` additionally passes an episode when its coverage reached 0.95 at any step, as LeRobot and many papers count success. It computes the same metrics from the rows' `gt_max_coverage_per_seed` and `wm_max_coverage_per_seed` and reports them under `summary.verdicts_ever`. `summary.verdicts` stays the final-coverage verdict, and without the flag the summary is unchanged. Result files written before these per-seed fields existed cannot give the `ever` verdict.

### Verdict ceiling (`benchmarks/chaos_merge.py`)

Push-T's closed loop is chaotic: moving the block by less than a millimetre can flip an episode's physics verdict, so no evaluator can reach kappa 1. `benchmarks/chaos_map.py` reruns each (policy, start state) episode with imperceptible block perturbations; for episode $j$ let $p_j$ be the share of its copies that succeed. The **flip rate** is the share of start states with $0 < p_j < 1$. The best possible evaluator knows every $p_j$ but not which copy happens, so it predicts the more likely verdict (pass when $p_j > 0.5$; at $0.5$ either, counted as half a pass, $v_j = \tfrac12$). Its expected agreement and kappa are the ceilings:

```math
A^\ast = \frac1m \sum_j \max(p_j, 1 - p_j), \qquad
g = \frac1m \sum_j p_j, \quad w = \frac1m \sum_j v_j, \quad
p_e = g\,w + (1 - g)(1 - w), \qquad
\kappa^\ast = \frac{A^\ast - p_e}{1 - p_e}
```

With no flips both ceilings are 1 ($\kappa^\ast$ is undefined when every verdict is the same). `benchmarks/chaos_merge.py` merges chaos-map part files made with the same settings (horizon, copies, perturbation size, task, planner scene, MuJoCo version, success threshold; it refuses others) and reports the flip rate and both ceilings per policy and for the whole track. Read a world model's verdict kappa against $\kappa^\ast$ of the same track, not against 1.

Every task needs its own ceiling. Any task with a T-like block works with `--env-id`. Success is the task's own threshold (`success_coverage`), and `--spec KIND[:ARG,...]` adds any policy kind. `--parts N` splits the start states into N ranges, keeps each finished range as `<out>.part<k>.json`, and merges them into `--out` with `chaos_merge.py`, so a long map keeps its finished parts. The same commands, one per task:

| Task | Command |
| --- | --- |
| Push-T | `python benchmarks/chaos_map.py --expert-eps 0 --spec chase:0 --seeds 30 --parts 3 --out chaos_pusht.json` |
| Push-L | `python benchmarks/chaos_map.py --env-id ModoPushL-v0 --expert-eps 0 --spec chase:0 --seeds 30 --parts 3 --out chaos_pushl.json` |
| Push-U | `python benchmarks/chaos_map.py --env-id ModoPushU-v0 --expert-eps 0 --spec chase:0 --seeds 30 --parts 3 --out chaos_pushu.json` |
| Push-T with posts | `python benchmarks/chaos_map.py --env-id ModoPushTPosts-v0 --expert-eps 0 --spec chase:0 --seeds 30 --parts 3 --out chaos_posts.json` |
| Insertion | `python benchmarks/chaos_map.py --env-id ModoInsert-v0 --spec insertctl:0 --spec spiral:0 --seeds 30 --parts 3 --out chaos_insert.json` |

`spiral` needs the spiral-search family (issue #418); without it, leave that `--spec` out. Each map costs (copies + 1) episodes per policy and start state. With the defaults that is 9 x 30 per policy, run separately. `--resume` continues an interrupted part.

## What to report first

Every Push-T pool contains two trivial anchors, `random` and `hold`, which leave the block where it starts, so any model ranks them below the others for free. They lift the all-policy Spearman (by a median of 0.047 over 139 stored files, `research/results/analysis/core_metrics_all.json`). `modo-eval` and the leaderboard therefore show the **core pool** (without the anchors, with its size) first and the all-policy numbers second; quote the core pool when you report a ranking result, and the verdict metrics next to it.

## Replay error (per policy)

`replay_t_err_cm@10/50/100`: each policy's true action sequence is replayed open loop in the world model, and the distance between the imagined and the true block position is reported in centimetres after 10, 50 and 100 steps. It measures prediction drift with the policy's influence removed.

## Soft ground truth (`summary.soft_verdicts`, opt-in)

With chaos, one physics episode per start state is a single draw of a coin. `--repeats K` (`run_benchmark(..., repeats=K)`) runs every (policy, start state) K more times with the block moved by at most 0.5 mm and turned by at most 0.1 degrees, the perturbations of the chaos map. Write $p_j$ for the share of the K + 1 episodes (the original included) that reach the task's threshold; each row gets these as `gt_success_prob_per_seed`. With $v_j$ the world model's verdict (1 pass, 0 fail), the summary reports:

- **Brier score** (`brier`, 0 is perfect): $\frac1m \sum_j (v_j - p_j)^2$. Even an evaluator that knows every $p_j$ cannot go below `brier_floor`, $\frac1m \sum_j p_j (1 - p_j)$.
- **Expected agreement** (`expected_agreement`): $\frac1m \sum_j [v_j p_j + (1 - v_j)(1 - p_j)]$, the chance that a verdict matches a fresh draw of physics. Its ceiling is `agreement_ceiling`, $\frac1m \sum_j \max(p_j, 1 - p_j)$, the agreement ceiling of the chaos map.
- **Calibration** (`ece`, `reliability`): the expected calibration error and reliability table of `benchmarks/coverage_calibration.py`, with the verdicts as predictions and $p_j$ as outcomes.
- `uncertain_share`: the share of episodes with $0 < p_j < 1$.

Without the option nothing changes. With it the run costs K + 1 physics episodes per (policy, start state) instead of one, and the copies are kept in the checkpoint.

## Per-policy bias (`summary.bias`, opt-in)

Rankings can be right while single verdicts are wrong because of per-policy bias, for example a model that under-rates the planner. With `--bias` (in `modo-eval` and `python -m modo_sim.bench.fidelity`) the result gains a `bias` block from `policy_bias` in `modo_sim/bench/metrics.py`. For each policy $i$ it takes the per-start-state differences $d_{ij} = w_{ij} - g_{ij}$ (imagined minus true final coverage). The start states are resampled with replacement 2000 times, using the same resample for every policy and a fixed seed. For each policy the block reports:

- `bias`: the mean of $d_{ij}$, with its 95% percentile interval;
- `p`: the two-sided p-value $\min\bigl(1,\ 2\min(\Pr[\bar d^* \le 0], \Pr[\bar d^* \ge 0])\bigr)$, computed with a +1 correction;
- `p_holm`: the Holm-adjusted p-value over the policies;
- `significant`: true when $p_{\text{holm}} < 0.05$.

`over_rated` and `under_rated` list the significant policies. Without the flag the result is unchanged.

## Confidence intervals (`summary.ci95`)

The start states are resampled with replacement 1000 times (`--bootstrap`), with the same resample for every policy. For each resample the policy means are recomputed and Spearman, MMRV and the mean absolute gap are recalculated. The interval is the 2.5th to 97.5th percentile. Resamples where a metric is undefined are left out and counted in `n_dropped`.

These intervals (and the verdict intervals above) cover start-state noise only. For variation between world-model training seeds, `benchmarks/seed_bootstrap.py` resamples seeds and then start states. It first checks that the files are one paired run (same task, protocol, horizon, split, start states, MuJoCo build, metric version, policies and identical ground truth; only the world model may differ) and refuses otherwise, then reports the all-policy pool and the core pool without `random` and `hold`. `verdict_seed_bootstrap` does the same for per-episode verdicts (kappa, false-fail and false-pass rates, agreement); on the three headline seeds (runs 88b-88d, 80 locked test states) it gives kappa 0.23 [0.15, 0.32] and a false-fail rate of 0.65 [0.56, 0.73] over all ten policies.


### How many start states? (`benchmarks/power_analysis.py`)

The intervals narrow as start states are added. `benchmarks/power_analysis.py` measures how fast, from stored result files and without new runs. For each file it subsamples `n` of the start states without replacement, from 5 up to all of them. At each `n` it takes the width of the 95% interval of the core Spearman and of the verdict kappa, using the same functions as `summary.core.ci95` and `summary.verdicts.ci95`. The median width over 20 subsamples gives one curve per metric. The reported number is the smallest `n` from which the median width stays below 0.1. When the file's own start states are not enough, it is written `>N`. "Stays below" matters for kappa: with a model that rarely passes an episode, small subsamples often contain no pass at all, and a single narrow width there means nothing. For censored files, `projected_needed` extrapolates with width ∝ 1/√n. That is a projection, not a measurement. When it would fall at or below the measured `N`, the fit disagrees with the data, and it is flagged rather than reported. The results for the files behind the leaderboard are in `research/results/analysis/start_state_power.json`.
## Pool difficulty (`summary.pool_difficulty`)

Spearman is easy to get high on a pool of clearly separated policies and hard on a pool of near ties, so rows from different pools are not directly comparable. New results therefore describe the core pool (`random` and `hold` left out) with `pool_difficulty` from `modo_sim/bench/metrics.py`:

- `true_spread_std`, `true_spread_range`: the spread of the policies' mean true scores $g_i$;
- `near_tie_share`: the share of policy pairs with $|g_i - g_j| \le 0.02$;
- `noisy_oracle_spearman`: the mean Spearman between $g$ and the means of a bootstrap resample of the start states (500 resamples, seeded). This is the agreement an evaluator reaches when its only error is the per-episode noise of physics at this number of start states: 1 for well-separated pools, lower with near ties;
- `spearman` and `spearman_relative_to_noisy_oracle`: the model's core Spearman, and that value divided by `noisy_oracle_spearman` (`null` when the reference is not positive or the model gives every policy the same score). This is a difficulty-adjusted ranking score that can be compared across pools.

The key is absent when the result has no per-start-state scores or fewer than three core policies. All other summary keys are unchanged.

## One implementation per metric

Every rank correlation, ranking metric, AUROC and bootstrap interval that the benchmark and its analysis scripts
report comes from `modo_sim.bench.metrics` (issue #434): `spearman`, `pearson`, `kendall_tau_b`, `mmrv`,
`pairwise_agreement`, `auroc` and `percentile_ci` (the percentile interval of bootstrap values). Scripts do not
keep their own copies. `tests/test_metrics_single_source.py` checks this:

- no script outside the library defines Spearman, Kendall tau-b or MMRV or calls SciPy's `spearmanr`. The
  one-off calibration scripts under `scripts/real2sim/` are kept as run records and are not changed;
- the library Spearman equals SciPy's, and the verdict AUROC equals the implementation it replaced, ties included;
- every public metric in `modo_sim.bench.metrics` is called by at least one test.

Moving the scripts to the library changed no committed result: the scripts with a `--check` mode
(failure clustering, validation loss, task aggregation) reproduce their files exactly.

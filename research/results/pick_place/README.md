# Pick-and-place results

## Success-based results (`pick_place_v1`, `ModoPickPlace-v1`, run 76)

The three run-70 world models, re-scored by success rate on 80 unseen start states, horizon 100, both rollouts stopping at the first success. One seed per model. Files: `fidelity_pp_{random,mix20,big_mix20}_s0_v1_80seeds_kaggle_run76.json`.

| World model | Success Spearman (95% interval) | Kendall tau-b | MMRV | Mean gap | Progress Spearman |
| --- | --- | --- | --- | --- | --- |
| `pp_random_s0` | 0.28 (0.09 to 0.28) | 0.30 | 0.863 | 0.267 | 0.90 |
| `pp_mix20_s0` | 0.96 (0.96 to 1.00) | 0.94 | 0.000 | 0.098 | 0.71 |
| `pp_big_mix20_s0` | 0.95 (0.94 to 1.00) | 0.92 | 0.000 | 0.039 | 0.88 |

Success rate, true (MuJoCo) / imagined:

| Policy | True | `pp_random_s0` | `pp_mix20_s0` | `pp_big_mix20_s0` |
| --- | --- | --- | --- | --- |
| expert, no noise | 1.00 | 0.00 | 0.76 | 0.96 |
| expert, 10% noise | 0.70 | 0.00 | 0.41 | 0.53 |
| expert, 25% noise | 0.16 | 0.01 | 0.06 | 0.09 |
| expert, 50% noise | 0.00 | 0.00 | 0.00 | 0.01 |
| `early_drop` | 0.31 | 0.03 | 0.16 | 0.31 |
| `push_only`, `random`, `hold` | 0.00 | 0.00 | 0.00 to 0.01 | 0.00 to 0.01 |

- The ranking reverses compared with the progress score. The random-data model, best on progress (0.905 in runs 74a to 74c), almost never imagines a successful place, so all pickers tie near zero and its success Spearman falls to 0.28.
- Both 20% expert models order the policies correctly in every pair (pairwise agreement 1.00, MMRV 0). They under-rate the noisy experts; the 256-wide model is closest to the true rates (mean gap 0.039 against 0.098).
- With 4 of 8 policies at a true success rate of 0, many scores tie. Intervals are bootstrap percentiles over start states. For the random-data model the point estimate sits at the upper end of its interval because resamples mostly add ties, and 4% of resamples are left out because every imagined score is zero and Spearman is undefined.
- Run 76 used commit `822a59c`, before `imagined_only` was added, so these files carry no imagined-only split.

The sections below used the older progress protocol and stay **exploratory**.

## Progress-based results (`ModoPickPlace-v0`, runs 70 and 74)

**Exploratory.** Everything on this page used the 0.8.0 protocol: the score was `progress` only (how far the cube got towards its resting place), over a fixed 100 steps, and the physics rollout kept stepping after a success. Progress is not task success: a model can rank policies well on progress while misjudging which ones place the cube. From 0.8.1 the benchmark (`pick_place_v1`, on `ModoPickPlace-v1`) ranks by success rate, stops both rollouts at the first success, and keeps progress as a secondary diagnostic. These three checkpoints will be re-scored under `pick_place_v1`.

Run 70 (Kaggle GPU): 2,000 random-play and 500 expert episodes, three World Model v0 variants, Fidelity Benchmark with 8 policies, 30 start states the training data never used, horizon 100.

| World model | Spearman (95% interval) | MMRV | Mean gap |
| --- | --- | --- | --- |
| `pp_random_s0`, random play only | 0.881 (0.62 to 0.95) | 0.049 | 0.181 |
| `pp_mix20_s0`, 20% expert | 0.762 (0.64 to 0.83) | 0.149 | 0.161 |
| `pp_big_mix20_s0`, 20% expert, 256-wide dynamics | 0.857 (0.76 to 0.90) | 0.051 | 0.131 |

What the per-policy rows show:

- Expert data makes the imagined clean expert accurate (0.91 against 0.98 true, final cube error 1.4 to 1.5 cm, against 0.79 and 3.7 cm with random data only), but it does not fix the ranking.
- All three models imagine progress that did not happen: `hold` never touches the cube (true 0.00), yet the models give it 0.28 to 0.38. Random play scores 0.22 to 0.24 against 0.03. On Push-T this kind of drift was small; on a 3-D task with a gripper it is the main error.
- `push_only` breaks the probe: its imagined final cube position is about 1 m from the truth on average, outside the table. The pusher's contact with the cube at table height is rare in the training data.
- The 20% expert model ranks `push_only` (true 0.47) below the noisy experts, which is where its lower Spearman comes from. The larger dynamics network repairs most of this (0.40 imagined) and has the lowest mean gap.

One seed per data setting and 30 start states: the intervals overlap, so these are first results, not a ranking of the three models.

## 80 start states (runs 74a to 74c)

The same three models on 80 unseen start states:

| World model | Spearman (95% interval) | MMRV | Mean gap | `hold` imagined (true 0.00) |
| --- | --- | --- | --- | --- |
| `pp_random_s0` | 0.905 (0.71 to 0.95) | 0.055 | 0.180 | 0.31 |
| `pp_mix20_s0` | 0.714 (0.64 to 0.81) | 0.225 | 0.151 | 0.34 |
| `pp_big_mix20_s0` | 0.881 (0.79 to 0.88) | 0.062 | 0.117 | 0.32 |

The 30-state picture holds. The 20% expert model ranks worst: it imagines `push_only` at 0.20 against 0.53 true, below the noisier pickers. The random-data model keeps the order better but misjudges the clean picker most (0.81 against 0.98). The wide network has the smallest gap. All three still imagine progress for `hold` and `random`.

## Is the imagined success rule the same as physics? (`success_rule_validation.json`)

Inside a world model, `pick_place_v1` judges success with `imagined_success`: the environment's rule rewritten for states alone (cube still between two steps instead of the simulator's cube velocity). `benchmarks/validate_pick_place_success.py` applies both rules to every step of true rollouts: 8 policies x 100 start states x 100 steps (episodes keep running after success, so states around the thresholds are tested too).

- Episodes: same outcome (succeeded or not) in 800 of 800. In the 233 episodes where both rules see a success, the first-success step is the same in 206; the imagined rule is 1 to 5 steps early in 25 and 1 step late in 2.
- States: 99.91% agreement over 80,000 states (69 false positives, 2 false negatives); 99.85% over the 15,703 states near a threshold (cube speed 0.02-0.08 m/s or fingers 2.6-3.6 cm open). The states of one episode are correlated, so the interval comes from resampling whole episodes within each policy: agreement 99.88% to 99.94%, false-positive rate 0.07% to 0.13% (95%).
- This is agreement on true trajectories. A world model can produce states and transitions these rollouts never contain, so the rule still has to be checked on generated states.
- The imagined rule is slightly more lenient than physics: most of its 69 extra successes come from the 10%-noise expert, whose random actions move a released cube on the platform.


## Failure stages (`stage_confusion`, issue #58)

Each episode is labelled with the furthest stage it reaches: none, reach, grasp, lift, carry, place or release. The labels come from `modo_sim.env.pick_place.stage_of`, using the 13-number state only, so physics and imagined episodes get the same rule. `summary.stage_confusion` crosses physics stages (rows) with imagined ones (columns), for all episodes and per policy.

- **Hand check** (`../analysis/pick_place_stage_check.json`, from `benchmarks/validate_pick_place_stages.py --episodes 10`). On 10 scripted-expert episodes, the state rule's grasp step matches MuJoCo's two-finger contact to within one step (same step in 8 of 10). Its place and release steps equal the environment's `placed` and success steps exactly. In random play, a two-finger contact can come from closed fingers resting on top of the cube, which is not a hold; the state rule correctly leaves such an episode at none.
- **`fidelity_pp_oracle_v1_80seeds_stages.json`** (physics oracle, task v1, 80 start states from 100000, horizon 100, commit `929d2dc`). Stage agreement is 1.0 on all 640 episodes, with every episode on the diagonal. The furthest stages are none 163, reach 38, grasp 61, lift 177, carry 8, place 18, release 175. This checks the pipeline; the world models' tables come from `research/notebooks/runs/kaggle_pick_place_stages_cpu.ipynb`, which re-scores the models of runs 77c, 80a and 80b.

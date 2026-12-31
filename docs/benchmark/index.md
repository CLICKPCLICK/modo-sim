# Fidelity Benchmark

**Question:** does a learned world model rank robot policies the way physics does?

A world model is only useful for evaluating or training robot policies if it can tell good policies from bad ones. The Fidelity Benchmark checks exactly that. Every policy in a fixed pool runs from the same start states twice: once in MuJoCo, and once closed-loop inside the world model, where the policy only sees what the world model predicts. Both runs are scored by how much of the target the block covers after 150 steps, and the two sets of scores are compared.

[Read a result file field by field](result-file.md) to interpret the JSON written by `--out`. Real robot episodes from any source are stored in [one record format](real.md), and [every real source at a glance](real.md#every-real-source-at-a-glance) says what each can and cannot show. Labs with a Push-T rig can run Modo's policies on their robot with the [Real Push-T Protocol](real-protocol.md). Whether results hold when policies act slower than 50 Hz is checked by [control-rate sensitivity](control-rate.md). Whether they hold when commands reach the robot late is checked by [actuation delay](action-delay.md). Whether they depend on how many actions a learned policy executes before it re-plans is checked by [action chunking](action-chunking.md). What each evaluator costs next to how faithful it is: the [cost-accuracy frontier](cost-frontier.md). Whether a comparison of world models survives leaving policies out of the pool: [pool stability](pool-stability.md). How to build and check a pool worth ranking: [pool design](pool-design.md). How pixel world models cope when the arm hides part of the T is measured by the [occlusion track](occlusion.md). What a learned success detector would cost compared with the coverage rule: [learned success detector](success-detector.md). On real TriFinger data, a world model's ranking of checkpoints is compared with cheap [offline ranking baselines](trifinger-ope.md). One score per method across tasks, with intervals, is on [one score across tasks](task-aggregation.md).

## The two numbers

- **Spearman rank correlation** (higher is better, 1.0 is perfect): does the world model put the policies in the same order as physics?
- **MMRV**, mean maximum rank violation (lower is better, 0 is perfect): when the world model swaps two policies, how far apart are they in true quality? Swapping two almost equal policies costs little; ranking a weak policy above a strong one costs a lot.

The **physics oracle** (MuJoCo judging itself, with the world model's observation pipeline) is the upper reference, and a **frozen world** (nothing moves) is the lower one.

### Episode verdicts

Spearman and MMRV compare policy means, so a model can rank well while calling single episodes wrongly: errors in opposite directions cancel in a mean. Every result therefore also has `summary.verdicts`, which compares each (policy, start state) episode as pass or fail (Push-T tasks: final coverage at least 0.95, the environment's success rule; pick-and-place: the success flag). It reports raw agreement, the agreement expected by chance, Cohen's kappa, the false-pass rate (passes in imagination, fails in physics), the false-fail rate and the signed pass-rate bias. A rate with no cases to count (for example false passes when physics never fails) is `null`, not 0. `benchmarks/verdict_report.py` computes the same for saved result files. How these verdict numbers change if the success threshold moves away from 0.95 is on [threshold sensitivity](threshold-sensitivity.md).

Verdicts and rankings both look only at the end of an episode. Since issue #473 every policy row also keeps step-level values per start state:

- `step_coverage_abs_error_per_seed`: the mean absolute gap between the imagined and the physical coverage curves over the imagined steps;
- `gt_steps_to_success_per_seed` and `wm_steps_to_success_per_seed`: the step at which coverage first reaches the success threshold, or the horizon plus one if it never does.

`benchmarks/verdict_report.py` summarises them as `step_level`: the mean per-step coverage error (overall and per policy) and how well the model predicts *when* episodes succeed. That is Spearman between model and physics steps to success over all episodes and over the policies' means, plus the mean gap on episodes where both succeed. Result files written before #473 have no step-level values and are reported without them.

Before trusting a verdict on a policy, it helps to know whether the policy goes where the world model has data. `modo-eval --ood-data DATASET` (the model's training episodes, `chunk_*/episode_*.npz`) gives every policy an out-of-distribution score, `ood_score` in its row. The score is the mean distance of the states it visits in physics during the benchmark to the five nearest training states, in standardised state space, divided by the same distance for held-out training states. A score of 1 means as close as the training data is to itself; larger means further out. The run prints the scores next to the results, and `summary.ood` gives, across policies, the Spearman correlation of the score with each policy's verdict error (1 minus its pass/fail agreement with physics) and with its absolute coverage gap. No extra rollouts are run, and without the flag nothing changes (`modo_sim/bench/ood.py`).

On the headline Push-T model (run 75a, protocol v0.1) Spearman is 0.98 but kappa is 0.24: the model ranks policies well, but its single-episode verdicts are only a little better than chance, and it fails 69% of the episodes that pass in physics. Use the benchmark to compare policies, not to judge single episodes.

To see where the episode verdicts disagree, draw one result file as a grid of policies by start states (`python benchmarks/plot_verdict_agreement.py result.json --threshold 0.95 --out verdicts.png`): each cell is an agreed pass, an agreed fail, a false pass or a false fail, with each policy's agreement rate beside its row.

### Protocol versions

The full specification is on [Fidelity Protocol 1.0](protocol.md), and every metric's formula is on [Metric definitions](metrics.md). What a result does and does not show (simulator reference, ranking versus single episodes, which models fit, the policy pool, real data) is on [What the benchmark shows](scope.md). A separate study, [Exploitability](exploitability.md), asks whether a planner that optimises inside the world model finds actions the model over-rates. [Rollout-free baselines](baselines.md) compares the world model's ranking with signals that need no rollouts (fitted Q evaluation, world-model replay error, policy action error), and [Linear and k-NN dynamics](simple-dynamics.md) gives world models with no neural network as a lower bound. A [state diffusion model](state-diffusion.md) adds a third model family, one that samples the next state, and a [small latent JEPA-style model](latent-jepa.md) predicts embeddings of future frames on a CPU. The [meta-evaluator](meta-evaluator.md) asks whether combining those signals ranks better than any one of them. [Active evaluation](active-evaluation.md) asks which few physics episodes rank the policies best when the world model chooses them.

| Protocol | Flag | What happens at the hand-over to the world model |
| --- | --- | --- |
| v0 | `--protocol v0` | MuJoCo executes raw position targets; kept for the record only |
| v0.1 (legacy) | `--protocol matched` | Both sides execute the same delta actions, but the policy is restarted when imagination begins |
| v0.2 | `--protocol v0.2` | As v0.1, and the policy is fed the context states it saw in physics, so imagination continues the same episode |
| **1.0 (default)** | `--protocol 1.0` | The v0.2 rollouts; results also report Spearman without the trivial `random` and `hold` policies ("core") and carry `protocol_version` |

The leaderboard's first table uses Protocol 1.0; its older tables and most of the paper's tables use v0.1. Scores from different protocols are not comparable.

### Seeds

A headline over several world-model training seeds should include seed variance. `benchmarks/seed_bootstrap.py` takes the result files of one run with different seeds and gives a two-level bootstrap interval (resample seeds, then start states). For runs 75a to 75c: Spearman 0.968, 95% interval [0.867, 0.988].

## Tracks

| Track | Task | Policies | Seeds |
| --- | --- | --- | --- |
| GPU track | `ModoPushT-v0` | 10 close Diffusion Policy checkpoints from [`clickpclick/modo-fidelity-kit`](https://huggingface.co/clickpclick/modo-fidelity-kit), plus `random` and `hold` | 50 |
| CPU track | `ModoPushT-v0` | 10 small CPU-trained Diffusion Policy checkpoints, plus `random` and `hold` | 20 |
| Mixed-family track | `ModoPushT-v0` | 5 kit checkpoints, the scripted planner at 3 noise levels, `random` and `hold` | 30 |
| Push-L track | `ModoPushL-v0` | 7 Push-L Diffusion Policy checkpoints, plus `random` and `hold` | 20 |
| Push-L mixed-family track | `ModoPushL-v0` | 5 Push-L Diffusion Policy checkpoints, the scripted planner at 3 noise levels, `random` and `hold` | 30 |
| Posts mixed-family track | `ModoPushTPosts-v0` | 5 posts Diffusion Policy checkpoints, the scripted planner at 3 noise levels, `random` and `hold` | 30 |

Current scores are on the [leaderboard](leaderboard.md); what they mean is in [Benchmark results](results.md).
To inspect two result files without running another benchmark, use `python scripts/diff_results.py A.json B.json`.
It prints summary metrics and each policy's mean true and imagined coverage side by side, and warns about different pools or start states.

## Evaluate a LeRobot policy

Install the `train` extra and LeRobot, then run a pretrained Hub policy or a local
`save_pretrained` folder on CPU:

```bash
python examples/evaluate_lerobot_policy.py clickpclick/modo-pusht-diffusion --episodes 10
```

The example uses deterministic episode seeds and prints how many episodes reached the Push-T success threshold.
Use `--convention gym_pusht` for a checkpoint trained in LeRobot's original 0-to-512 pixel coordinate frame.
The adapter renders images itself when the checkpoint needs them; the Modo environment stays in state-only mode.

## Score your own world model

Any world model can be scored, whatever its architecture. Subclass `WorldModelAPI` in `benchmarks/world_model_api.py` and implement two methods: `reset(frames, actions)` receives the first real frames of an episode and the actions between them, and `step(action)` imagines one 20 ms step. Both return the pose the model sees, `[pusher_x, pusher_y, t_x, t_y, cos(yaw), sin(yaw)]` in metres; how the model gets it (a probe on latents, a pose estimator on decoded frames) is up to you.

```python
from benchmarks.world_model_api import WorldModelAPI

class MyWorldModel(WorldModelAPI):
    name, context = "my_wm", 2
    def reset(self, frames, actions, states=None): ...   # frames: (2, 128, 128, 3) uint8 -> poses (2, 6)
    def step(self, action): ...                          # delta action (2,) -> pose (6,)
```

The quickest way to score it is one command. It downloads the policy kit, checks your model (wrong shapes, units or yaw conventions are caught in seconds), runs a track, lists the policy pairs your model puts in the wrong order, and prints a submit link with your scores filled in:

```bash
pip install "modo-sim[train]"
modo-eval --world-model my_package.my_module:MyWorldModel                 # quick check: 3 checkpoints, 5 start states
modo-eval --world-model my_package.my_module:MyWorldModel --track mixed   # leaderboard track
```

`--track gpu` runs the GPU track (10 checkpoints, 50 start states). Try `--world-model kit` first to see the output for the reference world model.

`--track mixed-long` [EXPERIMENTAL] runs the mixed pool (10 policies) on full 300-step Push-T episodes with 40 start states, where compounding errors are larger. It costs about 2.7 times the mixed track; `modo-eval --track mixed-long --dry-run` prints the cost in episode steps, plus a world-model time estimate when the model passes the API check. It is not a leaderboard track.

`--env-id ModoPushL-v0` or `--env-id ModoPushTPosts-v0` scores a model of the other push tasks. Their Diffusion Policy checkpoints are not in the kit, so these tasks use a scripted-planner pool: `quick` (planner at noise 0 and 0.5, random, hold; 5 start states) and `mixed` (planner at noise 0, 0.25, 0.5 and 0.75, random, hold; 30 start states). They are checks, not leaderboard tracks. On Push-L with the physics oracle, the quick track on 2 start states takes about 6 minutes on 2 CPU cores.

For full control over policies, seeds and horizon, the two steps are also scripts:

```bash
python benchmarks/check_world_model.py --world-model my_package.my_module:MyWorldModel
python benchmarks/fidelity.py --world-model my_package.my_module:MyWorldModel --policies dp_pusht_state_step*.pt
```

**Confidence intervals.** The result JSON keeps every policy's coverage for every start state, and `summary['ci95']` gives 95% bootstrap intervals for Spearman, MMRV and the mean coverage gap (start states resampled together for all policies; `--bootstrap 0` turns it off). Close policy pools give wide intervals, which is why tracks use many start states.

**Faster scoring.** A model can also implement `reset_batch(frames, actions)` and `step_batch(actions)` with a leading batch dimension and set `batched = True`; `fidelity.py --batch` then rolls out all start states of a policy together. World Model v0 does this: its own computation runs 2.8 times faster on two CPU cores for 30 start states, with the same poses up to floating-point rounding. Models without it keep working; the base class falls back to one copy of the model per start state.

**Leaderboard:** the public policy set is on Hugging Face as [`clickpclick/modo-fidelity-kit`](https://huggingface.co/clickpclick/modo-fidelity-kit); results and the submission steps are in [`benchmarks/LEADERBOARD.md`](https://github.com/CLICKPCLICK/modo-sim/blob/main/benchmarks/LEADERBOARD.md).

**Velocities inside the world model.** A world model returns poses, but state-based policies (Diffusion Policy, behaviour cloning) also read velocities. By default they get a one-step finite difference of the predicted poses, which is the average over the last 20 ms rather than the simulator's instantaneous velocity; for the pusher the difference is large (RMSE 0.26 m/s against a spread of 0.63). `--velocity learned` uses `modo_sim.neural.velocity.LinearVelocityEstimator` instead, a linear map from the last three finite differences and the last two actions (RMSE 0.05; refit with `training/fit_velocity_estimator.py`). It works with any world model. `--velocity controller` (`ControllerVelocityEstimator`) needs no training: the pusher is a position-controlled slide joint, so without contact one control step is an affine map of its start velocity and the change of its target, measured once in MuJoCo with contacts switched off; the estimator runs that map over the last executed actions (exact to 1e-4 m/s without contact, approximate during a push). Block velocities stay finite differences. `--world-model oracle-true-velocity` gives policies the simulator's own velocities and is the reference for this effect. To separate the pusher's channel from the block's, `--world-model oracle-velocity:{none,pusher,block,both}` gives the physics oracle's policies the simulator's velocity for that part and finite differences for the other (`none` is the benchmark oracle, `both` matches `oracle-true-velocity`); `benchmarks/velocity_factorial.py` turns the four result files into main effects and the interaction with paired intervals, and `research/notebooks/runs/kaggle_velocity_factorial_oracle_cpu.ipynb` runs the four cells on one ground-truth cache. Learned world models have no true velocity of their own, so for them only the pusher factor can change (`--velocity controller` against `diff`; runs 91 and 92).

**Image-predicting world models (Push-T).** A model that predicts frames instead of poses needs only `reset(frames, actions)` and `step(action) -> (128, 128, 3)` uint8 frame. Score it with `--world-model frames:my_package.my_module:MyFrameModel`: every real and imagined frame is then read by the standard pose reader (`modo_sim.bench.pose_reader`), the same for every model. The reader needs no training; it fits the block's projected silhouette and the pusher's to colour masks of the overhead camera. On 120 random rendered poses the block position error has a median of 0.5 mm and a 95th percentile under 2 mm (largest 4.1 mm), the yaw error a median of 0.25 degrees (largest 1.3), and the pusher a median of 0.55 mm. `--world-model oracle-readout` is the physics oracle read through the same reader, the reference for what the reader itself adds. Frames must look like Modo's renders (same camera and colours). `examples/frame_model_template.py` is a working template (a toy model that moves only the pusher's pixels); from the `examples` folder run `modo-eval --world-model frames:frame_model_template:ToyFrameModel --track quick`, then replace the toy model with yours.

**Frames lag the state by 2 ms.** Rendered frames show the scene at the start of the last 2 ms physics step of each 20 ms control step, while the recorded state is the end of it: MuJoCo renders the positions computed before the last integration. A moving pusher (about 20 mm per control step) appears about 1.5 to 2 mm behind its recorded position; the slower block much less. This is far below world-model errors (centimetres) and is kept so that frames stay identical to those every stored result and dataset used.

**Real robot data.** `benchmarks/real_pusht_track.py` scores a world model on the real Push-T dataset of Diffusion Policy: from each held-out window it predicts the real T 1 s and 3 s ahead, given Modo renders of the real start and the real pusher motion, and is compared with a T that never moves and with Modo's default and fitted physics. The track file is built by `scripts/real2sim/dynamics/export_track.py`.

**Without ground truth.** `benchmarks/cross_data_agreement.py` tests a check that needs no physics: the gap between the scores of two world models trained on different data. On the existing results it tracks the random-data models' scoring errors (AUROC 0.96 on Push-T, 0.92 on posts, for errors above 0.05), unlike the spread between seeds trained on the same data; it does not say which model is wrong ([results](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/results/analysis/cross_data_agreement.json)).

Two reference models bracket every result: `--world-model oracle` runs MuJoCo itself from the true state (upper bound, it should match ground truth almost perfectly) and `--world-model frozen` moves the pusher but never the block (lower bound).

## Benchmark v0.1: matched actions, bounds and repeat runs

Checking the benchmark against a **physics oracle** (MuJoCo itself started from the true state, `--world-model oracle`) exposed a flaw in v0: MuJoCo executed the Diffusion Policy's raw position targets, but about a fifth of those targets are more than 2 cm away and cannot be expressed as one world-model action (1.0 = 2 cm per 20 ms step). Physics and imagination therefore executed different commands, which inflated every world model's error, the oracle's included. In **v0.1** (now the default, `--protocol matched`) MuJoCo executes exactly the delta commands the world model receives, and the oracle replays every policy with zero error. The v0 numbers above are kept for the record.

Same 12 policies and 20 seeds; world models retrained with three dynamics seeds (same autoencoder), mean ± standard deviation:

| Metric | Random data (n=3) | Random + 20% expert (n=3) | Physics oracle (upper bound) | Frozen world (lower bound) |
| --- | --- | --- | --- | --- |
| Spearman | 0.87 ± 0.01 | 0.88 ± 0.02 | 0.94 | -0.38 |
| Pearson | 0.97 ± 0.00 | 0.96 ± 0.01 | 0.99 | n/a (constant) |
| Mean absolute coverage gap | 0.125 ± 0.032 | **0.080 ± 0.012** | 0.033 | 0.397 |
| MMRV (lower is better) | 0.064 ± 0.009 | 0.071 ± 0.007 | 0.036 | 0.304 |
| Diffusion Policy replay error, 50 steps, cm | 4.5 ± 0.2 | **3.5 ± 0.3** | 0.0 | 10.1 |
| Diffusion Policy replay error, 100 steps, cm | 8.1 ± 0.1 | **6.4 ± 0.7** | 0.0 | 12.7 |

Three findings. (1) **The benchmark has a ceiling below 1.** Even exact physics reaches only Spearman 0.94 and MMRV 0.036 closed-loop: policies inside a world model observe velocities estimated from consecutive poses, and Push-T contact amplifies those small differences. Scores should be read against the oracle, and close policies need more than 20 seeds to separate. (2) **The data-coverage effect holds across seeds**: adding 20% expert data cuts replay error on policy-visited states by about a fifth to a quarter and the scoring bias by about a third, well outside the seed-to-seed spread. (3) It does **not** improve ranking; MMRV is slightly worse with expert data, though within about one standard deviation. Files: `research/results/push_t/fidelity_v01_cpu_*.json`, `research/results/push_t/fidelity_v01_cpu_summary.json`; table generated by `scripts/summarize_fidelity.py`.

## First results (protocol v0)

`benchmarks/fidelity.py` asks: **does a world model rank policies the way physics does?** Every policy runs from the same start states once in MuJoCo and once closed-loop inside the world model (state-based policies observe the probed state), both scored by T-block coverage after 150 steps. With the 10 Diffusion Policy checkpoints (3k to 30k steps) plus "random" and "hold" references, 20 seeds each. **The tables in this paragraph use the v0 protocol, which v0.1 below corrects:**

| Metric | World Model v0 (CPU) |
| --- | --- |
| Spearman rank correlation | 0.92 |
| Pearson correlation | 0.99 |
| Mean absolute gap in coverage | 0.12 |
| MMRV (lower is better) | 0.029 |

The world model orders the policies almost exactly as MuJoCo does but under-rates the good ones (about 0.55 imagined vs 0.71 true coverage for the final checkpoints). Replaying each policy's true actions open-loop gives larger T-block errors for the Diffusion Policy checkpoints (7 to 15 cm after 100 steps) than for the random-like references (3 to 4 cm), which is consistent with Hansen and Wang (2026): a world model trained only on random interaction is least reliable in the states that good policies visit. Full numbers: `research/results/push_t/fidelity_v0_cpu.json`.

**Data-coverage experiment.** To test that explanation, the same world model was retrained (same autoencoder, same dynamics budget) with 100 expert episodes (about 20% of frames) added to the 300 random ones. Evaluated on the same policies and seeds:

| | Random data only | Random + 20% expert |
| --- | --- | --- |
| Diffusion Policy replay error after 50 / 100 steps, cm | 5.7 / 9.8 | **4.3 / 7.5** |
| Mean absolute coverage gap | 0.118 | **0.065** |
| Spearman / Pearson | 0.92 / 0.99 | 0.91 / 0.97 |
| MMRV | 0.029 | 0.045 |
| Held-out random episodes, T-block error 50 steps ahead | 2.65 cm | 2.94 cm |

Covering the states good policies visit cut the world model's error there by about a quarter and halved its scoring bias, at a small cost on random-interaction states; the ranking stayed about the same. This is a single training run with 20 seeds per policy, so small differences (for example in MMRV) are within noise. Files: `research/results/push_t/fidelity_v0_cpu_mixed_data.json`, `research/results/push_t/world_model_v0_cpu_mixed_data_eval.json`.

```bash
python training/train_world_model.py --data data/pusht_random --episodes 3000
python benchmarks/fidelity.py --world-model runs/world_model/wm.pt --policies dp_pusht_state_step*.pt --seeds 50
```

## Related studies

- [Counterfactual action ranking](counterfactual.md): does the model order alternative action sequences from one state like physics?
- [Physical plausibility](plausibility.md): how often imagined rollouts put the block inside the pusher, jump, or move the block without contact.
- [Real episodes next to Modo](real-gallery.md): real Push-T frames beside Modo's render of the same state.
- [Ensembles across architectures](ensembles.md): do averaged or voted predictions of several world models beat the best one?
- [Per-goal fidelity](per-goal.md): on the goal track, which goals the model gets wrong.
- [Policy-family held-out evaluation](family-crossrank.md): do rankings carry over to behaviour cloning and PPO families?
- [Recorded rollouts](recorded-rollouts.md): score a model that needs a GPU from rollouts recorded elsewhere, checked by hash.
- [Sample efficiency](sample-efficiency.md): ranking and verdict fidelity against training data size for small CPU models.
- [Bias against policy strength](bias-vs-strength.md): does the world model's bias follow its training data?


## Long runs: stop and resume

The chaos map, fidelity and FQE benchmark scripts checkpoint completed work in
`<out>.partial.sqlite3` next to their final JSON. Keep this file (and any input
checkpoints/caches) when moving a run to another machine. Even without
`--resume`, a run writes a partial file and refuses to start over an existing
one. Stop before the host's time limit using a budget that leaves room for the
longest work unit and upload:

```sh
python benchmarks/fidelity.py --world-model oracle --out fidelity.json --max-minutes 690
python benchmarks/fidelity.py --world-model oracle --out fidelity.json --resume
```

The time limit is checked after completed work units (a rollout, a full policy
batch, an expert plan or an FQE estimate). Running parallel work finishes before
exit; a timed stop exits with code 3 and keeps the partial file. Use the same
scientific settings and inputs on resume; changing the worker count or time
budget is allowed. The partial file is removed only after the final JSON is
written successfully.

## Where a run spends its time

`benchmarks/fidelity.py --profile` (or `run_benchmark(..., profile=True)`) adds `summary.profile` to the result: wall-clock seconds and call counts per component, exclusive (time in a component that calls another measured component is counted once, in the inner one). The components are MuJoCo stepping (`physics_step`), rendering, state readouts (`observation`), policy calls, world-model calls, pose reading from frames or latents, reading and writing the ground-truth cache, the rest of the two rollout loops, and `other`. A policy's own planning (the scripted expert simulates its plans) counts as `policy`, and the physics oracle's simulation as `world_model`. The profile also records the batch sizes of `--batch`, how many ground-truth episodes came from `--gt-cache` and how many were rolled out, the time to serialise the result, the number of workers and the CPU. With several workers the component times are summed over processes. With `--resume`, only the work done in that run is timed. The numbers describe one machine: compare them only between runs on the same machine. The scores do not change with `--profile`, and the flag is not part of the `--resume` settings. Code: `modo_sim/bench/profiling.py`.

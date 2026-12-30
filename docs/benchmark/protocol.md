# Fidelity Protocol 1.0

Protocol 1.0 is the default of `modo-eval`, `benchmarks/fidelity.py` and `run_benchmark()`. It fixes how a policy is run in physics and inside a world model, so that two results are comparable only when both use it. The code is [`modo_sim/bench/fidelity.py`](https://github.com/CLICKPCLICK/modo-sim/blob/main/modo_sim/bench/fidelity.py) (`run_ground_truth`, `run_imagined`, `run_imagined_batch`, `PROTOCOLS`); the metrics are defined on [Metric definitions](metrics.md).

## What is fixed

| Item | Protocol 1.0 |
| --- | --- |
| Tasks | Push-T family: `ModoPushT-v0` (leaderboard), `ModoPushL-v0`, `ModoPushTPosts-v0`, `ModoPushU-v0`, `ModoPushTContact-v0`, `ModoPushTGoal-v0` |
| Physics | MuJoCo 4.2.0 (the `bench` extra pins it; outcomes differ between MuJoCo builds) |
| Control step | 20 ms (10 MuJoCo steps of 2 ms) |
| Action | A delta: the pusher target moves by up to 2 cm in x and y per step (values clipped to [-1, 1], scaled by 0.02 m) |
| Episode length | 150 steps (3 s) by default (`--horizon`) |
| Start states | Dev: seeds 200000, 200001, ...; locked test: seeds 900000-999999, opened only by `--split test --log-test-use "<reason>"`, which appends the use to `research/results/TEST_SEED_LOG.md`; any other request for these seeds is refused, in the scripts and in the Python API. Every result records `summary.split` (`test`, `dev`, `custom`, or `unlocked-test` for unit tests that set `MODO_ALLOW_TEST_SEEDS=1`, which is never official) |
| Score | Final coverage: the share of the target T covered by the block at the last step, from the block pose |
| Episode pass | Final coverage at least 0.95, the environment's success rule |
| Anchors | `random` and `hold` run in every track; "core" metrics leave them out |
| World-model checkpoint | The last checkpoint its training run saves (no selection on Fidelity scores or on validation loss) |

## One episode, step by step

For each policy and each start state:

1. **Physics (ground truth).** The environment is reset with the start seed. The policy observes the 11-D state at every step. Every action it outputs is turned into the delta command that MuJoCo executes (`to_delta`), and the final coverage is recorded. The first frames, states and executed actions are kept.
2. **Hand-over.** The world model's `reset` receives the first `context` real frames (`K`, set by the model) and the `K - 1` delta actions executed between them. Only models that declare `privileged = True` (the physics oracles) also receive the true states.
3. **Policy continues.** The policy is not restarted. It is first shown the states it saw in physics before the hand-over, so action chunks, noise and planner memory continue the same episode (this is what changed from protocol v0.1).
4. **Imagination.** From step `K - 1` to the horizon, the policy observes the state rebuilt from the model's predicted poses and outputs an action; the same `to_delta` conversion gives the delta the model receives in `step`. Velocities in the rebuilt state are finite differences of the last two predicted poses over 20 ms (`--velocity diff`, the default; `--velocity learned` uses a linear estimator, `sg` and `kalman` model-free filters, and `controller` the pusher's known position controller).
5. **Scoring.** Each imagined pose is scored with the same coverage function as physics. On `ModoPushTGoal-v0` both sides, and the planners' own simulators, use the target the environment drew for that seed.
6. **Replay.** Separately, the policy's executed physics actions are replayed open loop in the model, giving the replay error after 10, 50 and 100 steps.

The world model never sees the true state after the hand-over and never sees physics frames beyond the first `K`.

## Which checkpoint is scored

A world model is scored with the last checkpoint its training run saves, the one a user would download. Picking another checkpoint by its Fidelity score would tune the model on the benchmark, and picking it by validation loss is not reliable either: across the twelve dose-study models a lower held-out prediction error did not reliably mean a better evaluator (issue #457). How much the choice matters is measured by `benchmarks/checkpoint_selection.py` (issue #456): it scores several checkpoints of one model on the same track (`--run`, resumable) and reports, per checkpoint, Spearman and kappa with start-state intervals, the range of each across checkpoints and whether that range is wider than the typical interval, and the lowest ranking agreement between two checkpoints. `training/train_ensemble_dynamics.py --save-every N` keeps the intermediate checkpoints of the small CPU state model for this study.

## What a result file holds

- `summary`: Spearman, Kendall tau-b, pairwise agreement, MMRV and mean absolute gap over all policies; `summary.core`, the same without `random` and `hold`; `summary.ci95`, start-state bootstrap intervals; `summary.verdicts`, the episode verdicts; `protocol_version: "1.0"`, `first_seed`, the MuJoCo and modo-sim versions, the command and the git commit.
- `summary.environment` (newer files only): the Python, NumPy, PyTorch, MuJoCo and Gymnasium versions, the operating system, the CPU model and the GPU name (or `null`). Physics and network outputs can differ in the last digits between these builds and machines, so this record explains differences between two runs of the same command. It is not part of the protocol and is not compared by `modo-eval verify`.
- `policies`: for each policy, the true and imagined mean final and maximum coverage, the replay errors and the per-start-state final coverages, from which every summary number can be recomputed.

## Versions

| Protocol | Flag | Difference |
| --- | --- | --- |
| v0 | `--protocol v0` | MuJoCo executes raw position targets; kept for the record only |
| v0.1 (legacy) | `--protocol matched` | Same delta actions on both sides, but the policy restarts at the hand-over |
| v0.2 | `--protocol v0.2` | As 1.0, without core metrics and `protocol_version` |
| **1.0** | `--protocol 1.0` (default) | The v0.2 rollouts, plus core metrics and `protocol_version` |

A draft of the next version, with the evidence each proposed change needs, is on [Protocol 1.1 (draft)](protocol-1.1.md); `--protocol 1.1` runs it but is never used for leaderboard entries.

Results from different protocols are not comparable. Physics rollouts are cached per policy, scene file, modo-sim version and MuJoCo version (`--gt-cache`), so a change to any of them gives new rollouts rather than reusing old ones.

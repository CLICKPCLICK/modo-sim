# Real Push-T Protocol 1.0: running Modo's policies on your robot

This page is for a lab with a Push-T rig: a pusher (a rod moved by a robot arm or a gantry) and a T-shaped block on a table, with a camera that tracks the block. If you run ten fixed policies from twenty fixed start poses and send back one line per episode, your results can be compared with what world models and Modo's simulator predict for the same policies and the same starts. Everything you need is in [`protocol/real_pusht/protocol.json`](https://github.com/CLICKPCLICK/modo-sim/blob/main/protocol/real_pusht/protocol.json); this page explains it.

## 1. Set up the scene

- **The T block and the goal.** The T is two rectangles: a bar of 18.0 x 4.4 cm and a stem of 4.4 x 13.2 cm, with the stem centred below the bar so that the bar's centre is 4.4 cm above the T's reference point and the stem's centre 4.4 cm below it. Mark the same T shape on the table as the goal.
- **Coordinates.** Use metres and radians in a frame with its origin at the goal T's reference point, x to the right and y towards the top of the goal T (the bar side). The goal pose is (0, 0, 0). The pusher's workspace is the square of half-width 0.315 m around the origin.
- **Tracking.** You need the block's pose (x, y, yaw) and the pusher's position at every control step, from your own tracker (markers or a pose estimator). Record which tracker and version you use.

## 2. Run the policies

- **Policies.** Ten policies, listed in `policies`. Five are Diffusion Policy checkpoints from the Modo policy kit on the Hugging Face Hub (`clickpclick/modo-fidelity-kit` at the pinned `revision`); check each file's SHA-256 against the protocol before you use it. Three are Modo's scripted planner with 0, 25% and 50% random actions, and two are references: random position targets, and holding the pusher still. Run them with `modo_sim.bench.policies.make_policy(spec)` using the `spec` given for each policy.
- **Inputs and outputs.** Each control step, the policy reads the 11-D state: pusher x, y and velocity, block x, y, cos(yaw), sin(yaw), block velocity and yaw rate. It returns a pusher position target in [-1, 1] of the workspace half-width (multiply by 0.315 m). Send that target to your pusher controller.
- **Timing.** 50 policy steps per second (one every 0.02 s), 150 steps per episode (3 s). If your robot cannot follow 50 Hz targets, write down what it does instead in `notes`.
- **Start poses.** Twenty start poses, listed in `start_poses`: block pose (`t_x`, `t_y`, `t_yaw`) and pusher position (`pusher_x`, `pusher_y`). Place the block and the pusher there before each episode, as closely as you can, and record the pose you actually started from in `notes` if it differs.
- **Seeds.** Each start pose has a `seed`. Call `policy.reset(seed)` with it at the start of the episode; it fixes the random draws of the planner's noise and of the random policy.
- **Every combination.** Run every policy from every start pose exactly once: 10 x 20 = 200 episodes. Do not rerun an episode because it went badly. If an episode is cut short by a hardware fault, rerun it and say so in `notes`.

## 3. Measure the outcome

At the last step, read the block's pose. The outcome is the **final coverage**: the share of the goal T's area covered by the block, between 0 and 1. Modo computes it from the pose with `MujocoBackend.coverage_from_pose`; you can compute it the same way. An episode is a **success** when the final coverage is at least 0.95. Keep the video of every episode.

## 4. Write the episode log

One record per episode, as a CSV file with a header row or as JSON (`[...]` or `{"episodes": [...]}`). [`protocol/real_pusht/episodes_template.csv`](https://github.com/CLICKPCLICK/modo-sim/blob/main/protocol/real_pusht/episodes_template.csv) has the columns.

| Field | What to write |
| --- | --- |
| `policy` | The policy's name from the protocol, e.g. `dp_pusht_state_step50000` |
| `start_pose_id`, `seed` | The start pose's id (e.g. `s200007`) and its seed |
| `steps` | 150 |
| `final_t_x`, `final_t_y`, `final_t_yaw` | The block's pose at the last step (m, m, rad) |
| `final_coverage` | The final coverage, 0 to 1 |
| `success` | `true` if `final_coverage` >= 0.95, otherwise `false` |
| `video`, `tracker` | The episode's video file and the tracker that measured the pose |
| `checkpoint_sha256` | For the five checkpoint policies: the SHA-256 of the file you loaded |
| `date`, `operator`, `robot`, `notes` | Optional |

## 5. Check and send

Check the log before you send it; the check lists every problem, and the same check runs when Modo receives it:

```
pip install "modo-sim[train] @ git+https://github.com/CLICKPCLICK/modo-sim"   # the protocol tools are newer than the last release
python -m modo_sim.real.protocol check --protocol protocol/real_pusht/protocol.json --episodes your_log.csv
```

The check refuses a log with a missing or repeated episode, a wrong seed or start pose, an unknown policy, a checkpoint with another SHA-256, a step count other than 150, a `success` that does not follow the 0.95 rule, or a `final_coverage` more than 0.02 away from the coverage of the reported final pose. When it reports no problems, `score` turns the log into a result:

```
python -m modo_sim.real.protocol score --protocol protocol/real_pusht/protocol.json --episodes your_log.csv \
    --lab "your lab" --out real_outcomes.json
```

To compare a rerun with an earlier log of the same protocol (or a real log with the MuJoCo dry run), add `--baseline earlier_log.csv` to `check`. Episodes are matched by policy and `start_pose_id`, never by row order, and the report lists pairs missing or unexpected relative to the baseline, repeated pairs, and every pair whose success changed, with the coverage change next to it. Both logs must pass the protocol check first; otherwise the comparison is skipped, because a pose missing from both logs would still match pair by pair. This section is advisory: it does not change the check's exit code.

With `--world-model-result` (a Modo Fidelity result of a world model on start states from 200000, horizon 150, or a `{"world_model": ..., "scores": {policy: [20 coverages]}}` file) the result also compares the real outcomes with the world model's predictions: ranking agreement and per-episode verdicts, in the layout of every other Modo result. Send the log, the videos (or where to get them) and a short description of your rig by opening an issue on the Modo repository.

## Try the protocol without a robot

`modo_sim.real.protocol_dryrun` runs the whole protocol with MuJoCo standing in for the robot, so the pipeline can be checked before anyone runs a real episode:

```
python -m modo_sim.real.protocol_dryrun --policies expert_eps0 random hold --poses 3 --out-dir runs/dry_run
python -m modo_sim.real.protocol_dryrun --kit-dir kit --out-dir runs/dry_run_full      # all ten policies, 20 poses
```

Every episode is run from the protocol's seed for its 150 steps. The simulated robot drives the pusher at most 2 cm per step towards the policy's target, as the benchmark executes actions, and the final T pose is read from the simulator. Each episode is written as one row of the lab log (`OUT_DIR/episodes.csv`, the template's columns). The protocol's checker then reads that file back and the scorer scores it, exactly as for a lab. The scored outcomes are compared with the direct Fidelity Benchmark result for the same policies and start states (`OUT_DIR/benchmark.json`, the physics oracle), and the two must agree to 1e-6 in every episode's coverage. `OUT_DIR/dry_run.json` says whether they do, per policy. The command exits with 1 if they do not.

The checkpoint policies need the Modo policy kit (`--kit-dir`, the folder holding `policies/*.pt` at the protocol's revision). Episodes already in the log are kept when the command runs again, so an interrupted run continues. The full pack costs 200 episodes plus a benchmark run of the same policies and start states, so about twice a Fidelity run of the pack on 20 start states.

## How many episodes a claim needs

Twenty episodes per policy is enough for some claims and far from enough for others. The table gives the episodes per policy needed for common targets, for three **chaos rates**: the chance that a real episode ends the other way (success instead of failure or the reverse) even with the same policy and start pose, because pushing is sensitive to small differences. Chaos makes policies look more alike, so it raises the episodes needed. Pairwise rows use a two-sided two-proportion test at level 0.05 with power 0.8; ranking rows are simulated (2000 runs) and ask that the observed success rates rank the policies with a Spearman correlation of at least 0.8 in 90% of runs; the last rows are the size of a 95% interval for one rate at its widest (rate 0.5), which chaos does not change.

<!-- power-table:start -->
| Target | chaos 0 | chaos 0.05 | chaos 0.1 |
| --- | --- | --- | --- |
| pairwise: success rates 0.45 vs 0.55 | 392 | 484 | 613 |
| pairwise: success rates 0.40 vs 0.60 | 97 | 120 | 153 |
| pairwise: success rates 0.35 vs 0.65 | 43 | 53 | 67 |
| ranking: 10 policies, rates 0.1 to 0.9, Spearman >= 0.8 in 90% of runs | 10 | 15 | 20 |
| ranking: 10 policies, rates 0.3 to 0.7, Spearman >= 0.8 in 90% of runs | 50 | 60 | 80 |
| one rate (success or verdict agreement) to +-0.1, 95% interval | 97 | 97 | 97 |
| one rate (success or verdict agreement) to +-0.05, 95% interval | 385 | 385 | 385 |

With the protocol's 20 episodes per policy, the smallest difference in success rate around 0.5 that a pair of policies shows (power 0.8, level 0.05) is 0.43 at chaos 0, 0.48 at chaos 0.05, 0.54 at chaos 0.1.
Ranking 10 policies with true rates spread evenly from 0.1 to 0.9 from 20 episodes each gives a Spearman of chaos 0: median 0.95, 10th percentile 0.90; chaos 0.05: median 0.94, 10th percentile 0.87; chaos 0.1: median 0.92, 10th percentile 0.83.
Ranking 10 policies with true rates spread evenly from 0.3 to 0.7 from 20 episodes each gives a Spearman of chaos 0: median 0.81, 10th percentile 0.61; chaos 0.05: median 0.77, 10th percentile 0.55; chaos 0.1: median 0.73, 10th percentile 0.47.
<!-- power-table:end -->

The table is printed by `python benchmarks/power_analysis.py --real-protocol` (`modo_sim.real.power`). In short: twenty episodes per policy rank policies whose success rates are far apart, but telling two close policies apart needs many times more (the first rows). Measure your rig's chaos rate by repeating a few episodes from the same start pose, and say in your report which claims your episode count supports.

## Scoring from video [EXPERIMENTAL]

A lab with only video can get the final pose and coverage from the episode's last frame. `modo_sim.real.outcome_frame` reads the T with the standard pose reader and scores it with the task's rule: coverage of the goal T at the read pose, and success at the task's threshold.

```
python -m modo_sim.real.outcome_frame final_frame.png                 # pose, coverage and success as JSON
python -m modo_sim.real.outcome_frame --report 40 --out report.json   # accuracy on rendered frames with known poses
```

`--report` renders known poses, half of them within 3 cm and 0.3 rad of the goal where coverage decides success, and reports the coverage error and how often success is read right.

Accuracy limits:

- The frame must look like Modo's overhead view: 128 x 128 pixels, the camera straight above the goal, a blue block. A real frame first goes through the photo tools of the [real data page](real.md) (rectification and recolouring).
- The reader's own small pose error moves coverage a little, so an episode that ends just above or below the threshold can be read on the wrong side of it. `--report` gives the size of that margin; report episodes inside it as borderline.
- Lighting, shadows, motion blur and a T of another size or colour are not covered by the report on renders.

Use `tracker: "pose reader (final frame)"` in the episode log for outcomes read this way.

## What this protocol does not cover

- It fixes what is run and how the outcome is measured, not your hardware. Differences in friction, pusher size, control rate and tracking error between labs stay in the results, so say what your rig is.
- Twenty start poses give a coarse ranking of ten policies; the table above shows which claims need more.
- The start poses are the first twenty start states of Modo's benchmark (seeds 200000 to 200019), so simulated and world-model results for the same starts already exist.

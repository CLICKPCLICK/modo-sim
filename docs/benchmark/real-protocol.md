# Real Push-T Protocol 1.0: running Modo's policies on your robot

This page is for a lab with a Push-T rig: a pusher (a rod moved by a robot arm or a gantry) and a T-shaped block on a table, with a camera that tracks the block. If you run ten fixed policies from twenty fixed start poses and send back one line per episode, your results can be compared with what world models and Modo's simulator predict for the same policies and the same starts. Everything you need is in [`protocol/real_pusht/protocol.json`](../../protocol/real_pusht/protocol.json); this page explains it.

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

One record per episode, as a CSV file with a header row or as JSON (`[...]` or `{"episodes": [...]}`). [`protocol/real_pusht/episodes_template.csv`](../../protocol/real_pusht/episodes_template.csv) has the columns.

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

With `--world-model-result` (a Modo Fidelity result of a world model on start states from 200000, horizon 150, or a `{"world_model": ..., "scores": {policy: [20 coverages]}}` file) the result also compares the real outcomes with the world model's predictions: ranking agreement and per-episode verdicts, in the layout of every other Modo result. Send the log, the videos (or where to get them) and a short description of your rig by opening an issue on the Modo repository.

## What this protocol does not cover

- It fixes what is run and how the outcome is measured, not your hardware. Differences in friction, pusher size, control rate and tracking error between labs stay in the results, so say what your rig is.
- Twenty start poses give a coarse ranking of ten policies; how many episodes a given claim needs is a separate question.
- The start poses are the first twenty start states of Modo's benchmark (seeds 200000 to 200019), so simulated and world-model results for the same starts already exist.

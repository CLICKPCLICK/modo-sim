# Occlusion track: the arm in view [EXPERIMENTAL]

On a real robot the arm often hides part of the object from the camera. Pixel world models are scored on clean Push-T frames, where nothing hides the T. The occlusion track gives the world model its context frames with the arm in view, while physics, policies and ground truth stay Push-T's, and reports fidelity per occlusion level.

```
python -m modo_sim.bench.fidelity --world-model frames:package.module:Class --view arm \
    --expert-eps 0 0.1 0.2 0.3 0.5 --cem-eps 0 0.3 --chase-eps 0 0.3 --seeds 30 --out arm_view.json --resume
python benchmarks/occlusion_track.py arm_view.json
```

In Python: `run_benchmark(world_model, ..., view="arm")`. The run costs about as much as the same run without `--view arm`, plus one colour and two segmentation renders per stored frame; `--resume` continues an interrupted run.

## The frames

`modo_sim.bench.arm_view.ArmView` draws each Push-T state as the top camera sees it in the scene of `ModoArmPushT-v0`: the block where the state puts it, and the pusher held by the SO-ARM100, whose joints come from that environment's inverse kinematics with the tip over the pusher (pointing down, warm-started from the previous frame of the episode). Only the picture changes: the frames the ground truth stores, and every score computed from states, are the standard ones. The arm comes from the south edge of the table, so it covers the T when the pusher is on the T's far side.

Seen from straight above, the gripper covers the pusher itself. A model or pose reader that finds the pusher by its red colour, such as the standard pose reader used for `frames:` models, therefore does not see it and returns no pose; such episodes are scored as failures and counted in `summary.n_nonfinite_episodes`. That is part of what the track measures.

## The occlusion level

For every frame, `ArmView.occlusion` is the share of the block's pixels, visible with the arm hidden, that the arm covers when it is drawn (from MuJoCo's segmentation render). An episode's occlusion is the mean over the world model's context frames, and each row of the result has `occlusion_per_seed`.

`summary.occlusion_levels` groups every (policy, start state) episode into three levels: 0 to 5% (the arm clear of the T or nearly), 5 to 25% and 25 to 100%. Per level it gives the number of episodes, their mean occlusion, the mean absolute gap between the world model's and physics' final coverage, and the share of episodes whose success (final coverage at least the task's threshold) the world model gets right. `benchmarks/occlusion_track.py RESULT` prints this as a table.

The levels come from where the policies happen to put the pusher, so they hold different episodes; compare a model's levels with each other, and with the same model's run without `--view arm`, rather than reading one level alone. The summary's `world_model` ends in `+arm_view` and has `view: "arm"`; results without the option do not have these fields. No results for this track are published yet.

## Limits

- One arm, one camera, at Push-T's frame size; no shadows of the arm on the T beyond what MuJoCo's renderer draws.
- The arm's pose follows from the pusher's position alone, so it is the same for every policy at the same pusher position.
- Only the context frames change. Models that read states (the oracle, state models) are unaffected.

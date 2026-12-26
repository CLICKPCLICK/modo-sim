# Physical plausibility of imagined rollouts

Coverage-based scores cannot see some failures. A world model can put the block inside the pusher, move it farther in one step than any push could, or let it slide away when nothing touches it, and still reach a good final coverage. `modo_sim/bench/plausibility.py` counts these failures from the imagined poses and the task's known shapes. The counts are reported for model builders and are **not** used in verdicts.

## Checks

Each check runs per imagined step, from pose `t-1` to pose `t` (one step is 20 ms). The shapes come from the scene: the pusher is a disc of radius 2.2 cm, and the block footprint is the union of its boxes (`MujocoBackend.t_boxes`). The same code therefore works for Push-T, Push-L, Push-U and the posts task.

| Check | A step is flagged when | Default |
|---|---|---|
| `penetration` | the pusher disc overlaps the footprint by more than the tolerance (depth = radius − distance from the pusher centre to the footprint) | 1.5 cm |
| `teleport` | the pusher moves more than the limit, the block centre moves more than the limit, or the block turns more than the limit | 4 cm, 2.5 cm, 20° |
| `contactless_motion` | the block centre moves more than the tolerance while the pusher is farther than the contact gap from the footprint both before and after the step | 3 mm, gap 2 cm |

`any` flags a step that fails at least one check. `plausibility()` returns two things for each check:

- `rates`: the share of imagined steps flagged;
- `episodes_with`: the share of episodes with at least one flagged step.

It also returns the thresholds used. Steps are counted from the last context pose, so only imagined steps count. Non-finite poses are skipped, because the benchmark already counts them as `nonfinite_episodes`.

## How the thresholds were set

The defaults sit above what the simulator itself does. On physics rollouts of the scripted expert (ε = 0 and 0.5), random and hold policies, Push-T dev seeds, the largest values seen were:

- penetration: 1.1 cm. Contacts in the scene are soft (`solref` 0.02), so a hard push sinks the pusher about a centimetre into the block;
- pusher step: 3.1 cm;
- block step: 1.6 cm;
- turn: 11° per step;
- block step with the pusher more than 1 cm away: 6 mm. The block keeps sliding briefly after contact ends, which is why the contact gap is 2 cm.

All thresholds are fields of `Thresholds` and can be changed per call.

## Running it

```bash
python benchmarks/plausibility.py --world-model kit --expert-eps 0 0.5 --references --seeds 30 --out plausibility.json
```

The script runs the benchmark's own closed-loop imagined rollouts (Protocol 1.0 hand-over, matched context). It writes one plausibility block per policy and one for all policies. The physics oracle gives (near) zero rates; `tests/test_plausibility.py` checks this.

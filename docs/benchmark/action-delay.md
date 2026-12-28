# Actuation delay: do rankings and verdicts hold when commands arrive late?

A real robot acts on a command one or more control steps after the policy sends it, and sometimes loses one. Modo's simulator has no delay, so its rankings may flatter reactive policies. `benchmarks/action_delay.py` runs the Fidelity Benchmark on the same pool with every policy's commands arriving `d` control steps (20 ms each) late and reports whether the physics ranking and the world model's scores change.

**How a delay is run.** `make_policy(("delay", d, drop, *spec))` (`modo_sim.bench.policies.DelayedPolicy`) passes each command on `d` steps after the policy sends it; until the first command arrives the robot holds the pusher where it is, and a lost command (probability `drop`, seeded per start state) leaves the current one in force. Physics and the world model see the same delayed commands with their usual 20 ms steps and 150-step horizon. `d = 0, drop = 0` is the benchmark as it is, value for value.

```
python benchmarks/action_delay.py --world-model kit/world_model/wm.pt --policies kit/policies/dp_pusht_state_step{10000,30000,50000,70000,90000}.pt \
    --expert-eps 0 0.25 0.5 --seeds 30 --delays 0 1 2 4 --out-dir runs/action_delay
```

This is the mixed pool at 0, 20, 40 and 80 ms of delay; it costs about four mixed-pool Fidelity runs. Each delay's result is written to `OUT_DIR/delay_<d>.json` and reused when the command runs again; `--resume` continues an interrupted delay from its checkpoint. `OUT_DIR/action_delay.json` has, per delay, the same fields as the [control-rate comparison](control-rate.md): the physics ranking against no delay (Spearman, Kendall tau-b, rank moves, mean coverages) and the world model's agreement and verdicts. `--drop p` adds command loss at every delay.

**For environments.** `gym.make("ModoPushT-v0", action_delay=d, action_drop=p)` applies, at each step, the action sent `d` steps earlier (before that, the pusher holds still: zero deltas, or a position target at the pusher), and loses each sent action with probability `p` (the env's own seeded generator). When nothing arrives at a step (still in transit, or lost), position mode keeps the current target and delta mode applies a zero delta, so the pusher does not move that step. The benchmark's delayed policies (above) send position targets, so there a lost command always means holding the target. Both default to the environment as before.

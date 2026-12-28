# Control rate: do rankings and verdicts hold when policies act slower?

Modo's policies act every control step, 50 times a second. Real robots often run a policy slower than their low-level controller, for example 10 Hz. `benchmarks/control_rate.py` runs the Fidelity Benchmark on the same pool at several policy rates and reports whether the physics ranking of the policies and the world model's scores change.

**How a slower rate is run.** At rate divisor `k` each policy is asked every `k` control steps and its position target is held in between, as a robot whose controller keeps following the last command would do (`make_policy(("rate", k, *spec))`, `modo_sim.bench.policies.SampleHoldPolicy`). Physics and the world model keep their 20 ms steps and the 150-step horizon (3 s), so only the policy's decision rate changes. Divisor 1 is the benchmark as it is, value for value.

```
python benchmarks/control_rate.py --world-model kit/world_model/wm.pt --policies kit/policies/dp_pusht_state_step{10000,30000,50000,70000,90000}.pt \
    --expert-eps 0 0.25 0.5 --seeds 30 --divisors 1 2 5 --out-dir runs/control_rate
```

This is the mixed pool (five Diffusion Policy checkpoints, the planner at three noise levels, random and hold) at 50, 25 and 10 Hz; it costs about three mixed-pool Fidelity runs. Each rate's result is written to `OUT_DIR/rate_<k>.json` and reused when the command runs again; `--resume` continues an interrupted rate from its checkpoint. `OUT_DIR/control_rate.json` has, per rate:

| Field | Meaning |
| --- | --- |
| `physics_vs_base` | Spearman and Kendall tau-b between the policies' true mean coverages at this rate and at the default rate, which policies change rank and by how much, and the mean coverages |
| `world_model` | The world model's ranking agreement at this rate (Spearman, core Spearman, MMRV, mean gap), its episode verdicts (kappa, agreement, false pass and false fail rates) and its mean coverages |

**For environments.** `gym.make("ModoPushT-v0", action_repeat=k)` makes one `env.step` apply the action for `k` control steps of 20 ms (the physics timestep is unchanged), so an agent acting through the environment runs at `50 / k` Hz. The default, 1, is the environment as before. With position actions this holds the target; with delta actions the same step is repeated `k` times.

The same comparison under uncertain physics parameters, with the policies fixed, is the [domain-randomised oracle](randomised-oracle.md).

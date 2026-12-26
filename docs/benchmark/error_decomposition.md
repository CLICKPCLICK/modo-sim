# Error decomposition [EXPERIMENTAL]

**Question:** when a world model misjudges an episode, where does the error come from: reading the frames, predicting one step, errors piling up, or the policy reacting to wrong predictions?

`benchmarks/error_decomposition.py` runs the same (policy, start state) episodes once in MuJoCo, rendering every frame, and measures the world model at four nested stages. Each stage adds one source of error to the previous one.

| Stage | What the model gets | Compared with |
| --- | --- | --- |
| (a) perception | `reset` on the true context frames (a privileged model also gets the true states, so it scores 0 here) | the true poses of those frames |
| (b) one-step | at every `--one-step-every`-th step, `reset` on the true frames and actions up to that step, then one `step` with the action physics executed (teacher forcing) | the true pose one step later |
| (c) open loop | the context, then the delta actions physics executed, replayed without policy feedback | the true final pose |
| (d) closed loop | the benchmark's own Protocol 1.0 rollout, where the policy acts on the model's poses | the true final pose |

Each stage reports the block position error (cm) and the coverage error, `|coverage(predicted pose) - coverage(true pose)|`, which is the quantity the benchmark scores.

**Attribution.** The stage coverage errors are $P$, $O$, $L$ and $C$ for (a) to (d). The closed-loop error $C$ is split into four parts:

- perception $= P$;
- one-step $= \max(O - P, 0)$;
- compounding $= \max(L - \max(O, P), 0)$: error that grows when predictions are fed back into the model under fixed actions;
- closed-loop feedback $= C$ minus the three parts above: the effect of the policy reacting to the model's poses. It is negative when that feedback corrects part of the error.

The shares are these parts divided by $C$. Because the stages are nested rather than independent, the split shows where to look first; it is not an exact accounting.

The physics oracle with true velocities scores 0 at every stage, which the tests check.

```bash
python benchmarks/error_decomposition.py --world-model kit --expert-eps 0 0.5 --seeds 5 --out decomposition.json
```

No results are published for this study yet.

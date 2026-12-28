# Action chunking

Modern learned policies predict a chunk of actions and execute several of them open-loop before they plan again. Diffusion Policy predicts `Tp` actions and executes the first `Ta`; chunked behaviour cloning (`training/train_bc.py --chunk --execute`) predicts `chunk` and executes `execute`. A world model may judge a policy that re-plans every step differently from one that commits to eight moves at a time. `benchmarks/action_chunking.py` runs the Fidelity Benchmark on the same pool and start states with every learned policy executing `n` actions per plan, and once as the policies are, and reports whether the physics ranking and the world model's scores change.

## Run it

```bash
python benchmarks/action_chunking.py --world-model kit/world_model/wm.pt --policies kit/policies/dp_pusht_state_step{10000,30000,50000,70000,90000}.pt \
    --expert-eps 0 0.25 0.5 --seeds 30 --horizons 1 4 8 16 --out-dir runs/action_chunking
```

This is the mixed pool at execution horizons 1, 4, 8 and 16, plus the default setting; it costs about five mixed-pool Fidelity runs. Each setting's result is written to `OUT_DIR/exec_<n>.json` (`exec_default.json` for the policies as they are) and reused when the command runs again; `--resume` continues an interrupted setting from its checkpoint. `OUT_DIR/action_chunking.json` has, per setting, the same fields as the [control-rate comparison](control-rate.md), against the default setting: the physics ranking (Spearman, Kendall tau-b, rank moves, mean coverages) and the world model's agreement, mean gap and episode verdicts.

Only learned policies change: the scripted planner, random and hold already re-plan every step, so they stay in the pool as they are and every setting ranks the same policies. A horizon longer than a policy's predicted chunk is refused (`n` must be between 1 and `Tp`, or `chunk` for behaviour cloning). `--bc` adds chunked behaviour-cloning checkpoints.

## For your own policies

`make_policy(("chunk", n, "dp", path))` is a Diffusion Policy that executes `n` actions per plan. At the policy's own default horizon it is the policy itself: the same actions, name and ground-truth cache key. At another horizon its name gets `@exec<n>`. A policy class can take part by exposing `default_execute`, `max_execute` and `set_execute(n)`.

## Limits

- The world model and physics keep their 20 ms steps and the 150-step horizon; only how often the policy re-plans changes.
- LeRobot and other outside policies are not wrapped yet: they keep their own chunking.

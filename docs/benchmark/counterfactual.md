# Counterfactual action ranking [EXPERIMENTAL]

**Question:** from one state, does the world model order alternative action sequences the way physics does?

The Fidelity Benchmark checks whether a model ranks *policies*. A planner inside a model needs a related but different skill: ranking candidate *action sequences* from the same state. Yu et al. (2026) call this counterfactual action fidelity. A model can rank policies well and still order candidate pushes badly, which is exactly what a planner would exploit. `benchmarks/counterfactual_ranking.py` measures it. It is a study script, separate from `modo-eval`'s tracks.

## What it does

From each benchmark start state the model gets its usual Protocol 1.0 context: the first real frames and actions, and the context states only for privileged models. Then `K` candidate sequences of `--horizon` delta actions are built (default 16 sequences of 60 actions):

- the scripted planner's own sequence from that state, executed in MuJoCo after the context;
- `K - 1` copies of it with Gaussian noise of growing size (standard deviation from `--noise-min` to `--noise-max`), clipped to the action range, so the candidates span good to poor.

Every candidate is executed in MuJoCo after the same context actions, and also imagined by the model. Each side is scored by its final coverage. When the model has `reset_batch` / `step_batch`, all candidates are imagined in one batch.

## What it reports

Per start state:

- the **Spearman** correlation between true and imagined coverage over the candidates;
- the **top-1** hit: whether the candidate the model rates best is also best in physics, within 0.01;
- the **regret**: the true coverage lost by picking the model's favourite.

The summary averages these over start states. A start state whose candidates all reach the same true coverage has no ranking, so it is left out of the Spearman mean. The physics oracle gives 1.0, which the tests check.

The result records the number of candidates, the horizon, the noise range, the start states and the world model's SHA-256. Each start state is saved under `<out>/states/` as soon as it finishes, so a stopped run resumes.

```bash
python benchmarks/counterfactual_ranking.py --world-model kit --seeds 20 --out runs/cf_kit
```

No results are published for this study yet.

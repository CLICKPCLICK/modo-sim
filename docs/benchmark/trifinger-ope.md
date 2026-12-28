# TriFinger: offline ranking baselines [EXPERIMENTAL]

On real data a world model has to beat cheap offline signals. `benchmarks/trifinger_ope.py` ranks the released TriFinger push checkpoints (see [TriFinger push policies](real.md#trifinger-push-policies-released-checkpoints)) from logged real episodes alone, with no simulator and no world model, and compares each ranking with reference scores of the same checkpoints.

```
python benchmarks/trifinger_ope.py --records records/trifinger_push_real_expert \
    --checkpoints checkpoints/push --reference reference_rates.json \
    [--world-model world_model_scores.json] --out trifinger_ope.json
```

`--reference` and `--world-model` are JSON objects `{checkpoint name: score}` (the name is the checkpoint's file name without its extension). The script does not supply reference scores: they come from the user, for example the checkpoints' success rates on real robots. Each checkpoint's work is kept in `<out>.partial.json` and reused when the same command runs again with the same settings and files; `--max-minutes` stops between checkpoints (exit code 3).

## What each baseline needs

| Ranking | Needs | Score of a checkpoint |
| --- | --- | --- |
| `fqe` | Logged transitions with rewards (a record set of TriFinger episodes; the reader keeps the dataset's rewards as `reward`), and the checkpoint's torques at every logged observation | Fitted Q evaluation, the procedure and code of Modo's Push-T baseline (`benchmarks/fqe_baseline.py`): Q(o, a) fitted to `(1 - gamma) * r + gamma * Q(o', pi(o'))` with rewards rescaled to [0, 1] by their range in the data; the score is Q at the first observation of every episode with the checkpoint's own torques |
| `logged_return` | Logged episodes with rewards and torques, and the checkpoint's torques at every logged observation | The mean per-step reward of the logged episodes whose torques are closest to what the checkpoint would have done at the same observations (mean squared difference over the episode), over the closest `--match-fraction` (10%, at least one episode) |
| `world_model` | A world model's scores of the checkpoints (`--world-model`), for example closed-loop success inside a learned TriFinger model | As given |

Each ranking is compared with the references over the checkpoints that both have: Spearman, Kendall tau-b, pairwise agreement and MMRV (`modo_sim.bench.metrics`). The output file has, per ranking, `needs`, `scores` and `ranking`; `logged_return` also has, per checkpoint, how many episodes matched, their mean torque difference and their success rate. The script prints the rankings as a table.

## Limits

- FQE learns from the logged policies' actions only; for a checkpoint that acts unlike any of them, Q is extrapolated (clipped to [0, 1], as on Push-T).
- The matched return only knows the logged behaviour: a checkpoint unlike every logged policy is scored by the episodes that happen to be least unlike it.
- Both baselines score the start states of the logged episodes, not a fixed set of start states.
- No results for this track are published yet.

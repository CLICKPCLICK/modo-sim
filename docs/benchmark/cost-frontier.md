# Cost-accuracy frontier

People choose an evaluator by what it costs as much as by how well it ranks policies. `benchmarks/cost_frontier.py` puts every world model with committed results on one chart: what one imagined episode costs on a CPU against how faithfully the model ranks policies (core Spearman with physics).

- **Cost** comes from the profiler (`fidelity.py --profile`) on a short run of each model on CPU (`modo_sim/bench/cost.py`). It counts the world model's own calls, reading poses from frames and the rest of the imagined rollout, per imagined episode. Policy time is left out, because it is the same whichever evaluator judges the policy. The table also gives seconds per world-model step and PyTorch FLOPs per step (counted with `torch.utils.flop_counter`). A model that computes outside PyTorch, such as the physics oracle, has no FLOPs to count and shows n/a.
- **Fidelity** is read from the committed result files listed for each model in `benchmarks/cost_frontier_models.json`: the mean core Spearman and MMRV over those files. Every model on the chart must be scored on the same pool, start states and horizon; the script refuses anything else.
- **Frontier**: a model is on it when no other model is both at most as expensive and at least as faithful, and better in one of the two.

Seconds describe the machine that measured them; the JSON records it for every row. Compare rows measured on the same machine only.

## Run it

```bash
python benchmarks/cost_frontier.py --seeds 5 --horizon 150 \
    --model "World Model v0 (large, 20% expert data)=runs/wm_big_mix20_s0/wm.pt"
```

`--model` gives the checkpoint behind each config entry marked `REQUIRED`. The script writes the JSON (`--out`, by default in the results analysis folder), the plot (`--plot`, by default in the docs assets folder) and the table below, with the plot's alt text. Each model's measurement is kept in `<out>.partial.json` until the run finishes, so a second run continues where it stopped; `--fresh` measures again. To add a model, add an entry with its `load_world_model` spec and its result files on the same pool.

## Frontier

<!-- cost-frontier -->
Not measured yet: the table and plot are written by `benchmarks/cost_frontier.py`.
<!-- /cost-frontier -->

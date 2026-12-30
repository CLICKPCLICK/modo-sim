# Sample efficiency: fidelity against training data size

How much random-play data does a small world model need before it ranks policies and gives verdicts like physics?
`benchmarks/sample_efficiency.py` answers this for the CPU state models of `modo_sim.neural.simple_dynamics`
(ridge or k-NN, numpy only).

```bash
python training/generate_dataset.py --policy random --episodes 3000 --out data/pusht_random
python benchmarks/sample_efficiency.py --data data/pusht_random --out runs/sample_efficiency \
    --sizes 100 300 1000 3000 --train-seeds 0 1 2 --seeds 30
```

Each point (data size, training seed) fits the model on a random subset of that many episodes and scores it with a
standard Protocol 1.0 run on a planner pool (`--pool mixed`: the scripted planner at noise 0, 0.25, 0.5, 0.75,
random and hold; no download). Points are folders with `point.json`, `model.npz` and `fidelity.json`.

- **Resume:** a point with `fidelity.json` is skipped and a fitted `model.npz` is reused, so a stopped run continues
  where it stopped. Files are written atomically.
- **Output:** `sample_efficiency.json` and `sample_efficiency.png`: Spearman and verdict kappa against data size, each
  point with its 95% start-state bootstrap interval, and the mean over training seeds.
- `--plot-only` collects and plots the points already scored.

Limits: the planner pool is smaller than the leaderboard's mixed track, and these are state models read from the
context frames, not image world models. No sweep result is committed yet; the full run is done separately.

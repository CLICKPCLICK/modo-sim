---
description: Interactive charts of the Modo Fidelity Benchmark. See which robot policies a world model over-rates or under-rates, and how expert training data changes its ranking.
---

# Explore the results

Two questions, answered with the benchmark's own result files. Every point links back to the JSON it came from.

## Which policies does a world model get wrong?

Each dot is one policy, scored by how much of the goal it covers after 150 steps. Across: its score in MuJoCo physics. Up: its score when the same policy runs inside the world model. A perfect world model puts every dot on the dashed line. Dots above the line are over-rated, dots below are under-rated. Pick a world model to watch the dots move; hover or tap a dot for its numbers.

<div class="modo-chart" data-modo-chart="scatter">Loading the chart…</div>

What to look for: with random training data only, the scripted planners (orange) sit below the line. The world model has rarely seen a skilled push, so it under-rates the best policy. Adding expert episodes pulls them back towards the line.

## How much expert data does a world model need?

Each world model here was trained on random interaction plus a share of scripted-expert episodes. Slide to a share to see its numbers; small dots are single training seeds, the line is their mean and the band is ± one standard deviation.

<div class="modo-chart" data-modo-chart="dose">Loading the chart…</div>

The ranking peaks at 30 to 40% expert data, then gets worse again. Past 40% the planner's own score keeps getting more accurate, but the world model starts to over-rate the Diffusion Policy checkpoints, so their order breaks. Seed-to-seed spread is as large as the gap between neighbouring shares, so read the shape of the curve, not single points. More detail in [Benchmark results](benchmark/results.md#how-much-expert-data-kaggle-runs-9-10-16-23-and-29).

## Use these numbers

The numbers come from [`research/results/`](https://github.com/CLICKPCLICK/modo-sim/tree/main/research/results) in the repository. To reproduce a point, see [Reproduce](reproduce.md); to put your own world model on these charts, [score it](benchmark/index.md#score-your-own-world-model) and [submit the result](benchmark/submit.md).

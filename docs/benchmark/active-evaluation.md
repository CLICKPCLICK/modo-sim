# Active evaluation

A world model can tell where policies are likely to differ. If only a few physics episodes can be afforded, can the model pick the ones that rank the policies best? `benchmarks/active_evaluation.py` answers this on the headline results (`modo_sim/bench/active_eval.py`).

After running every policy from a chosen set of start states, each policy's score is the world model's mean over all start states plus the mean physics-minus-model correction on the start states run so far. The model supplies the bulk and physics removes its bias. Three rules choose the next start state:

- **random**: uniformly among those not run yet (the baseline);
- **disagreement**: where the world model's predictions for the policies spread the most;
- **uncertainty**: where the three training seeds of the world model disagree the most, summed over policies.

The table gives the Spearman correlation with the physics ranking over all start states after 0 to 20 added start states, and the paired difference of each rule from random selection. Each repeat draws a random half of the start states as candidates; the same pools are used for every rule. Each start state costs one physics episode per policy. An estimate that ties every policy carries no ranking information and counts as 0.

```bash
python benchmarks/active_evaluation.py          # writes the JSON and the table below
python benchmarks/active_evaluation.py --check  # fails if either is out of date
```

<!-- active-evaluation -->
| Rule | 0 start states | 1 start states | 2 start states | 3 start states | 5 start states | 10 start states | 20 start states |
| --- | --- | --- | --- | --- | --- | --- | --- |
| random | 0.92 [0.92, 0.92] | 0.78 [0.52, 0.94] | 0.83 [0.62, 0.99] | 0.86 [0.67, 0.98] | 0.89 [0.74, 0.99] | 0.92 [0.79, 0.99] | 0.95 [0.87, 1.00] |
| disagreement | 0.92 [0.92, 0.92] | 0.87 [0.68, 0.94] | 0.89 [0.68, 0.98] | 0.88 [0.75, 0.99] | 0.90 [0.82, 0.99] | 0.92 [0.82, 0.99] | 0.93 [0.87, 0.99] |
| uncertainty | 0.92 [0.92, 0.92] | 0.63 [0.49, 0.78] | 0.74 [0.60, 0.88] | 0.77 [0.62, 0.94] | 0.78 [0.64, 0.94] | 0.82 [0.67, 0.96] | 0.94 [0.87, 1.00] |
| disagreement minus random | +0.00 [+0.00, +0.00] | +0.09 [-0.21, +0.39] | +0.05 [-0.15, +0.27] | +0.02 [-0.16, +0.23] | +0.01 [-0.15, +0.16] | -0.00 [-0.12, +0.16] | -0.02 [-0.10, +0.07] |
| uncertainty minus random | +0.00 [+0.00, +0.00] | -0.15 [-0.40, +0.16] | -0.09 [-0.30, +0.17] | -0.09 [-0.30, +0.15] | -0.11 [-0.30, +0.09] | -0.10 [-0.28, +0.06] | -0.00 [-0.08, +0.08] |

Spearman with the physics ranking over all 80 start states; mean and 95% interval over 200 random candidate pools of 40 start states. Each start state costs 10 physics episodes (one per policy). At 0 start states the estimate is the world model alone.
<!-- /active-evaluation -->

The physics ranking used as the target is the one over all 80 start states, which includes the chosen ones; with few start states that overlap is small. The candidate pools resample the same 80 start states, so the intervals describe the selection, not new start states.

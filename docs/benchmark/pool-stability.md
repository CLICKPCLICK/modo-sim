# Ranking under policy-pool changes

A benchmark result should not hinge on which policies happened to be in the pool. `benchmarks/pool_stability.py` takes every committed Fidelity result, groups the files that share an environment, policy pool, start states, horizon and protocol into a track, and asks, for every way of leaving 1, 2 or 3 policies out: do the world models of that track still come in the same order?

Each model is scored again on the remaining policies from the per-policy mean coverages in its result file, with Spearman against physics and with MMRV. The table gives, per track and number of policies left out:

- **order unchanged**: the share of left-out sets after which the models come in the same order as on the full pool;
- **best model kept**: the share after which the full pool's best model is still best;
- **mean Kendall tau-b** between the models' Spearman on the full pool and on the reduced pool.

The JSON (`research/results/analysis/`) also has the same for MMRV, how often two models next to each other in the full pool's order swap places, and each model's lowest and highest score. Values are rounded to four decimals. Files with no recorded first seed are skipped and listed there, because their start states cannot be matched. A pool never shrinks below four policies. A model whose score is undefined (it predicts the same coverage for every policy, as the frozen world does) ranks last.

```bash
python benchmarks/pool_stability.py          # writes the JSON and the table below
python benchmarks/pool_stability.py --check  # fails if either is out of date
```

<!-- pool-stability -->
| Track | Models | Left out | Order unchanged | Best model kept | Mean Kendall tau-b |
| --- | --- | --- | --- | --- | --- |
| ModoPushL-v0, 10 policies, 30 start states from 200000 | 8 | 1 | 30% | 100% | 0.88 |
| ModoPushL-v0, 10 policies, 30 start states from 200000 | 8 | 2 | 7% | 87% | 0.74 |
| ModoPushL-v0, 10 policies, 30 start states from 200000 | 8 | 3 | 1% | 77% | 0.61 |
| ModoPushL-v0, 6 policies, 30 start states from 200000 | 7 | 1 | 67% | 100% | 0.91 |
| ModoPushL-v0, 6 policies, 30 start states from 200000 | 7 | 2 | 33% | 100% | 0.84 |
| ModoPushL-v0, 16 policies, 30 start states from 200000 | 2 | 1 | 100% | 100% | n/a |
| ModoPushL-v0, 16 policies, 30 start states from 200000 | 2 | 2 | 100% | 100% | n/a |
| ModoPushL-v0, 16 policies, 30 start states from 200000 | 2 | 3 | 100% | 100% | n/a |
| ModoPushT-v0, 10 policies, 80 start states from 200000 | 50 | 1 | 20% | 100% | 0.81 |
| ModoPushT-v0, 10 policies, 80 start states from 200000 | 50 | 2 | 2% | 100% | 0.66 |
| ModoPushT-v0, 10 policies, 80 start states from 200000 | 50 | 3 | 0% | 100% | 0.54 |
| ModoPushT-v0, 7 policies, 80 start states from 200000 | 7 | 1 | 29% | 100% | 0.76 |
| ModoPushT-v0, 7 policies, 80 start states from 200000 | 7 | 2 | 5% | 100% | 0.56 |
| ModoPushT-v0, 7 policies, 80 start states from 200000 | 7 | 3 | 0% | 100% | 0.45 |
| ModoPushT-v0, 10 policies, 30 start states from 200000 | 6 | 1 | 50% | 100% | 0.92 |
| ModoPushT-v0, 10 policies, 30 start states from 200000 | 6 | 2 | 22% | 100% | 0.83 |
| ModoPushT-v0, 10 policies, 30 start states from 200000 | 6 | 3 | 8% | 100% | 0.73 |
| ModoPushT-v0, 10 policies, 26 start states from 200000 | 4 | 1 | 40% | 100% | 0.82 |
| ModoPushT-v0, 10 policies, 26 start states from 200000 | 4 | 2 | 13% | 93% | 0.63 |
| ModoPushT-v0, 10 policies, 26 start states from 200000 | 4 | 3 | 3% | 88% | 0.50 |
| ModoPushT-v0, 7 policies, 30 start states from 200000 | 3 | 1 | 71% | 100% | 1.00 |
| ModoPushT-v0, 7 policies, 30 start states from 200000 | 3 | 2 | 48% | 100% | 1.00 |
| ModoPushT-v0, 7 policies, 30 start states from 200000 | 3 | 3 | 29% | 100% | 1.00 |
| ModoPushT-v0, 6 policies, 30 start states from 200000 | 2 | 1 | 67% | 100% | 1.00 |
| ModoPushT-v0, 6 policies, 30 start states from 200000 | 2 | 2 | 40% | 100% | 1.00 |
| ModoPushT-v0, 17 policies, 50 start states from 200000 | 2 | 1 | 100% | 100% | 1.00 |
| ModoPushT-v0, 17 policies, 50 start states from 200000 | 2 | 2 | 99% | 99% | 0.99 |
| ModoPushT-v0, 17 policies, 50 start states from 200000 | 2 | 3 | 98% | 98% | 0.95 |
| ModoPushT-v0, 15 policies, 30 start states from 200000 | 2 | 1 | 100% | 100% | 1.00 |
| ModoPushT-v0, 15 policies, 30 start states from 200000 | 2 | 2 | 100% | 100% | 1.00 |
| ModoPushT-v0, 15 policies, 30 start states from 200000 | 2 | 3 | 99% | 100% | 0.99 |
| ModoPushT-v0, 12 policies, 50 start states from 200000 | 2 | 1 | 75% | 83% | 0.64 |
| ModoPushT-v0, 12 policies, 50 start states from 200000 | 2 | 2 | 62% | 68% | 0.32 |
| ModoPushT-v0, 12 policies, 50 start states from 200000 | 2 | 3 | 57% | 60% | 0.18 |
| ModoPushT-v0, 7 policies, 20 start states from 200000 | 2 | 1 | 71% | 100% | 1.00 |
| ModoPushT-v0, 7 policies, 20 start states from 200000 | 2 | 2 | 48% | 100% | 1.00 |
| ModoPushT-v0, 7 policies, 20 start states from 200000 | 2 | 3 | 29% | 100% | 1.00 |
| ModoPushT-v0, 10 policies, 27 start states from 200002 | 4 | 1 | 50% | 80% | 0.85 |
| ModoPushT-v0, 10 policies, 27 start states from 200002 | 4 | 2 | 29% | 69% | 0.73 |
| ModoPushT-v0, 10 policies, 27 start states from 200002 | 4 | 3 | 16% | 62% | 0.59 |
| ModoPushT-v0, 10 policies, 27 start states from 200003 | 4 | 1 | 70% | 100% | 0.92 |
| ModoPushT-v0, 10 policies, 27 start states from 200003 | 4 | 2 | 42% | 100% | 0.86 |
| ModoPushT-v0, 10 policies, 27 start states from 200003 | 4 | 3 | 22% | 100% | 0.80 |
| ModoPushT-v0, 7 policies, 50 start states from 500000 | 2 | 1 | 71% | 100% | 1.00 |
| ModoPushT-v0, 7 policies, 50 start states from 500000 | 2 | 2 | 48% | 100% | 1.00 |
| ModoPushT-v0, 7 policies, 50 start states from 500000 | 2 | 3 | 29% | 100% | 1.00 |
| ModoPushT-v0, 7 policies, 20 start states from 500000 | 2 | 1 | 86% | 100% | 1.00 |
| ModoPushT-v0, 7 policies, 20 start states from 500000 | 2 | 2 | 67% | 100% | 1.00 |
| ModoPushT-v0, 7 policies, 20 start states from 500000 | 2 | 3 | 46% | 100% | 1.00 |
| ModoPushT-v0, 10 policies, 80 start states from 900000 | 6 | 1 | 50% | 100% | 0.91 |
| ModoPushT-v0, 10 policies, 80 start states from 900000 | 6 | 2 | 22% | 100% | 0.82 |
| ModoPushT-v0, 10 policies, 80 start states from 900000 | 6 | 3 | 8% | 100% | 0.74 |
| ModoPushTContact-v0, 16 policies, 30 start states from 200000 | 2 | 1 | 100% | 100% | n/a |
| ModoPushTContact-v0, 16 policies, 30 start states from 200000 | 2 | 2 | 100% | 100% | n/a |
| ModoPushTContact-v0, 16 policies, 30 start states from 200000 | 2 | 3 | 100% | 100% | n/a |
| ModoPushTPosts-v0, 6 policies, 30 start states from 200000 | 5 | 1 | 67% | 100% | 1.00 |
| ModoPushTPosts-v0, 6 policies, 30 start states from 200000 | 5 | 2 | 40% | 100% | 1.00 |
| ModoPushTPosts-v0, 15 policies, 30 start states from 200000 | 4 | 1 | 67% | 100% | 0.89 |
| ModoPushTPosts-v0, 15 policies, 30 start states from 200000 | 4 | 2 | 47% | 99% | 0.82 |
| ModoPushTPosts-v0, 15 policies, 30 start states from 200000 | 4 | 3 | 33% | 93% | 0.75 |
| ModoPushTPosts-v0, 16 policies, 30 start states from 200000 | 2 | 1 | 100% | 100% | n/a |
| ModoPushTPosts-v0, 16 policies, 30 start states from 200000 | 2 | 2 | 100% | 100% | n/a |
| ModoPushTPosts-v0, 16 policies, 30 start states from 200000 | 2 | 3 | 100% | 100% | n/a |
| ModoPushU-v0, 6 policies, 30 start states from 200000 | 2 | 1 | 67% | 100% | 1.00 |
| ModoPushU-v0, 6 policies, 30 start states from 200000 | 2 | 2 | 40% | 100% | 1.00 |
| ModoPushU-v0, 16 policies, 30 start states from 200000 | 2 | 1 | 100% | 100% | n/a |
| ModoPushU-v0, 16 policies, 30 start states from 200000 | 2 | 2 | 100% | 100% | n/a |
| ModoPushU-v0, 16 policies, 30 start states from 200000 | 2 | 3 | 100% | 100% | n/a |

164 result files were skipped because they record no first seed; the JSON lists them, and MMRV, swaps of neighbouring models and per-model score ranges.
<!-- /pool-stability -->

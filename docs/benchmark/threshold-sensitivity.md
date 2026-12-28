# Sensitivity to the success threshold

An episode passes when its final coverage reaches the success threshold: 0.95 for Push-T, the environment's own success rule. Episode verdicts (kappa, agreement, false-pass and false-fail rates) depend on that number; rankings (Spearman, MMRV) do not. `benchmarks/threshold_sensitivity.py` sweeps the threshold over the headline results and scores the world model's verdicts against physics at each one.

Point values are means over the three training seeds of World Model v0. The 95% intervals resample seeds and then start states, as in the [baselines table](baselines.md). The pass rates show how many episodes count as a success at each threshold, in physics and in imagination.

```bash
python benchmarks/threshold_sensitivity.py          # writes the JSON, the plot and the table below
python benchmarks/threshold_sensitivity.py --check  # fails if the JSON or the table is out of date
```

<!-- threshold-sensitivity -->
![Line plot of Cohen's kappa and agreement between the world model's and physics' episode verdicts against the success threshold from 0.80 to 0.99, with 95% bands. Kappa is lowest (0.20) at 0.99 and highest (0.57) at 0.80.](../assets/threshold_sensitivity.png)

| Threshold | Physics pass rate | Model pass rate | Kappa | Agreement | False-pass rate | False-fail rate |
| --- | --- | --- | --- | --- | --- | --- |
| 0.80 | 0.50 | 0.54 | 0.57 [0.52, 0.62] | 0.79 [0.76, 0.81] | 0.25 [0.21, 0.29] | 0.17 [0.14, 0.21] |
| 0.85 | 0.42 | 0.47 | 0.54 [0.48, 0.59] | 0.77 [0.74, 0.80] | 0.24 [0.20, 0.28] | 0.21 [0.17, 0.26] |
| 0.90 | 0.28 | 0.33 | 0.43 [0.36, 0.48] | 0.76 [0.72, 0.79] | 0.21 [0.17, 0.25] | 0.34 [0.28, 0.41] |
| 0.93 | 0.21 | 0.25 | 0.35 [0.28, 0.43] | 0.77 [0.74, 0.81] | 0.17 [0.13, 0.20] | 0.45 [0.39, 0.52] |
| 0.95 (benchmark) | 0.12 | 0.13 | 0.23 [0.15, 0.32] | 0.83 [0.81, 0.86] | 0.10 [0.08, 0.13] | 0.65 [0.56, 0.73] |
| 0.97 | 0.10 | 0.08 | 0.24 [0.16, 0.33] | 0.88 [0.85, 0.90] | 0.05 [0.04, 0.07] | 0.73 [0.65, 0.79] |
| 0.99 | 0.08 | 0.05 | 0.20 [0.11, 0.30] | 0.90 [0.88, 0.92] | 0.04 [0.02, 0.05] | 0.79 [0.70, 0.86] |

10 policies x 80 start states, 3 model seeds; 95% intervals from 1000 resamples of seeds and start states.
<!-- /threshold-sensitivity -->

The benchmark keeps 0.95: it is the environment's success rule, fixed in [Fidelity Protocol 1.0](protocol.md), and moving it after seeing results would be tuning the test. This page shows how much a different choice would change the verdict numbers.

# Domain-randomised oracle [EXPERIMENTAL]

If Push-T's physics parameters are uncertain, the "true" ranking of policies is a distribution, not one ordering. `benchmarks/randomised_oracle.py` measures how much it moves. It runs the physics oracle on the same pool and start states under sampled physics and compares each run with Modo's default physics.

```
python benchmarks/randomised_oracle.py --intervals physics_intervals.json --policies kit/policies/*.pt \
    --expert-eps 0 0.25 0.5 --samples 20 --seeds 30 --out-dir runs/randomised_oracle
```

## Samples

Each sample changes the T block's physics in Push-T's scene:

- **What is scaled.** The sliding and turning friction loss and damping of the block's joints (`fl_xy`, `damp_xy`, `fl_yaw`, `damp_yaw`) and its contact friction (`mu`).
- **By how much.** The ratio of one bootstrap replicate of the real-to-sim fit to the fit's point estimate (`--intervals`: a JSON file with the fit's `point` estimate and its bootstrap `replicates`, one object of parameter values each, as the episode bootstrap of issue #420 writes it; a file with only `intervals` (`low`, `high` and `point` per parameter) also works).
- **Why ratios.** The fit identifies ratios better than absolute values, so samples are relative factors on Modo's defaults rather than the fitted values themselves. Drawing whole replicates keeps the parameters' correlation. A result without replicates is sampled uniformly within each interval.
- **Mass.** `--mass-range LO HI` also scales the block's density by a factor drawn in that range. It has no default, because the fit has no mass.

Only the ground truth changes: the scripted planners keep planning on the default scene, as a real controller plans with its nominal model. Sample 0 is default physics.

## Report

`OUT_DIR/randomised_oracle.json` has three parts:

- **Per sample:** the Spearman and Kendall tau-b of the policies' true mean coverages against default physics, and the policies whose rank moves. This is the same comparison as [control-rate sensitivity](control-rate.md).
- **Per policy:** the range of its ranks over all samples.
- **Verdict flips:** the share of (policy, start state) episodes whose pass or fail (final coverage at least 0.95) differs from default physics.

The summary gives the smallest and median Spearman over samples and the mean flip rate. Each sample's result is kept in `OUT_DIR/sample_<k>.json` and skipped when the command runs again. `--resume` continues an interrupted sample. A full run costs one oracle Fidelity run of the pool per sample. No results are published yet.

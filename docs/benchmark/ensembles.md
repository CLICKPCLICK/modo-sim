# Ensembles across architectures

Issue #439 asks whether combining world models of different architectures gives a better evaluator than the best
single model. `modo_sim.bench.ensemble` gives two ways to try it:

- `EnsembleWorldModel(members)` runs several world models side by side behind the world-model API and returns the
  mean predicted pose at every step (positions averaged, the block's yaw averaged as a unit vector). It is a normal
  world model, so `run_benchmark` scores it like any other.
- `combine_results(results, method)` combines committed Fidelity results that scored the same episodes, without
  running anything: `mean` averages the imagined final coverage per episode, `vote` takes the majority verdict. It
  refuses results whose policies, start states, horizon, protocol or physics outcomes differ.

## What the committed results show

`benchmarks/cross_family_ensemble.py` combines the dev-split mixed-track results (10 policies, 80 start states,
Protocol 1.0) of the convolutional transformer model (`tf`, run 94b), the extra-large convolutional model (`xl`,
run 94a), three training seeds each, and the kit's reference model (run 89d). The table below is generated; the
intervals are 95% bootstrap intervals over start states.

<!-- ensembles -->
| Model | Spearman | Kappa [95% interval] | False fail |
| --- | --- | --- | --- |
| tf s0 | 0.988 | 0.24 [0.15, 0.33] | 0.65 |
| tf s1 | 0.964 | 0.23 [0.13, 0.33] | 0.71 |
| tf s2 | 1.000 | 0.16 [0.07, 0.25] | 0.79 |
| xl s0 | 0.988 | 0.16 [0.07, 0.25] | 0.76 |
| xl s1 | 0.976 | 0.16 [0.07, 0.24] | 0.70 |
| xl s2 | 0.988 | 0.22 [0.14, 0.30] | 0.68 |
| kit | 0.891 | 0.02 [-0.03, 0.09] | 0.97 |

| Ensemble | Best member kappa | Mean: Spearman | Mean: kappa | Mean: false fail | Vote: kappa | Vote: false fail |
| --- | --- | --- | --- | --- | --- | --- |
| tf seeds (same architecture) | 0.24 (tf s0) | 0.988 | 0.25 [0.15, 0.35] | 0.77 | 0.19 [0.09, 0.29] | 0.80 |
| xl seeds (same architecture) | 0.22 (xl s2) | 0.988 | 0.26 [0.19, 0.34] | 0.71 | 0.23 [0.15, 0.31] | 0.74 |
| tf s0 + xl s0 (two architectures) | 0.24 (tf s0) | 1.000 | 0.23 [0.15, 0.31] | 0.72 | 0.14 [0.05, 0.21] | 0.88 |
| tf s0 + xl s0 + kit (three architectures) | 0.24 (tf s0) | 0.988 | 0.14 [0.05, 0.23] | 0.91 | 0.14 [0.06, 0.22] | 0.87 |
| tf + xl, all seeds (two architectures) | 0.24 (tf s0) | 0.988 | 0.28 [0.19, 0.36] | 0.77 | 0.20 [0.11, 0.28] | 0.85 |
<!-- /ensembles -->

Read with care:

- Averaging several models helps kappa a little at most: the best ensemble (all six `tf` and `xl` models) reaches
  0.28 against 0.24 for the best single model, and the intervals overlap. Ranking Spearman barely moves.
- Mixing in a much weaker model hurts: adding the kit's model drops kappa to 0.14. An ensemble is only as useful as
  its members are comparable.
- Majority voting is worse than averaging in every case here, and raises false fails.
- Averaging does not remove the bias against passes: false fail rates stay at 0.71–0.91.
- These are dev-split results, so they choose nothing on the locked test split. A run 92b result of the large model
  is not used: its physics outcomes differ from the others, and `combine_results` refuses it.

To rebuild: `python benchmarks/cross_family_ensemble.py` (`--check` in CI-style checks).

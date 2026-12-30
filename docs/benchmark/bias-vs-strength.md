# Does the world model's bias follow its training data?

Earlier results showed that a world model trained on random interaction under-rates the scripted planner, and that
expert data removes most of that bias. `benchmarks/bias_vs_strength.py` asks the general question on the committed
expert-dose results: for each model, is a policy's signed bias (imagined minus physics final coverage) related to how
strong the policy truly is, and does that relation change with the share of expert episodes in the training data?

## Design (fixed before the numbers)

- Files: World Model v0 on the Push-T mixed pool (5 Diffusion Policy checkpoints, the scripted planner at noise 0,
  0.25 and 0.5, random, hold), 30 start states, matched protocol; random data and 10, 20, 40, 60 and 80% expert
  episodes, three training seeds each (18 files). Each file is compared with its own physics; the physics scores of
  the files agree to 0.004.
- Per file: the slope of a line fitted to bias against true score over the policies, with and without the two
  reference policies, and the mean bias of each family.
- Question: random-data models under-rate strong policies (negative slope), and the slope rises towards 0 or above as
  expert data grows. Kill test: a slope that does not rise with the dose.
- These older files keep per-policy means only, so the spread shown is the range over training seeds, not a
  start-state interval.

## Results

<!-- bias-vs-strength -->
| Expert data | Slope, all 10 policies | Range over seeds | Slope, without random and hold | Range over seeds | Bias, scripted planner | Bias, Diffusion Policy |
| --- | --- | --- | --- | --- | --- | --- |
| 0% | -0.098 | [-0.117, -0.062] | -0.260 | [-0.388, -0.165] | -0.072 | -0.040 |
| 10% | -0.115 | [-0.179, -0.074] | -0.276 | [-0.299, -0.259] | -0.050 | -0.017 |
| 20% | -0.022 | [-0.053, +0.035] | -0.100 | [-0.140, -0.053] | -0.035 | +0.004 |
| 40% | -0.056 | [-0.120, -0.014] | -0.136 | [-0.267, -0.069] | -0.020 | +0.025 |
| 60% | +0.011 | [-0.007, +0.025] | -0.101 | [-0.187, -0.056] | +0.002 | +0.040 |
| 80% | +0.019 | [+0.013, +0.027] | -0.130 | [-0.163, -0.086] | +0.002 | +0.050 |

Spearman between expert dose and slope over all 18 files: 0.74.
<!-- /bias-vs-strength -->

## What this shows

- **The claim holds in part.** With random data, stronger policies are under-rated more (slope −0.10 over all
  policies, −0.26 without random and hold). The slope over all policies rises with expert data (Spearman 0.74
  between dose and slope over the 18 files) and crosses zero at 60–80% expert data when the reference policies are included.
- **Among the real policies it stays negative.** Without random and hold, the slope is negative at every dose
  (−0.10 to −0.14 from 20% expert data on): the strongest policies are still under-rated more than the weaker ones,
  only less so than with random data.
- **The bias moves from one family to the other.** The scripted planner's bias goes from −0.07 (random data) to
  about 0 (60–80% expert), while the Diffusion Policy checkpoints go from −0.04 to +0.05: expert-heavy models start
  over-rating the learned policies, which are weaker than the planner. So bias follows whichever behaviour dominates
  the training data.
- Limits: one task, one model architecture, 10 policies per file, three seeds per dose, and no start-state
  intervals. A slope over 8 to 10 policies is sensitive to single policies.

To rebuild: `python benchmarks/bias_vs_strength.py` (`--check` to verify).

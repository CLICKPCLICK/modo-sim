# Modo Fidelity Benchmark: leaderboard

Interactive view (sortable tables, the scores and files behind every row): [huggingface.co/spaces/clickpclick/modo-leaderboard](https://huggingface.co/spaces/clickpclick/modo-leaderboard).

**Question:** does a learned world model rank robot policies the way physics does?

Every policy runs from the same start states once in MuJoCo and once closed-loop inside the world model. Both runs are scored by T-block coverage after 150 steps, and the two sets of scores are compared. Protocol v0.1 (`--protocol matched`, the default up to release 0.8.1; on `main` the default is Fidelity Protocol 1.0): MuJoCo executes exactly the delta commands the world model receives.

**Known issue in v0.1.** When imagination begins, v0.1 restarts each policy, so a Diffusion Policy drops its current action chunk and noisy policies replay their random draws shifted in time. The imagined episode then follows a different policy sequence from the physics episode, and even the physics oracle does not repeat physics. Protocol v0.2 (`--protocol v0.2`) keeps each policy in step with its physics episode; with true velocities the oracle then repeats physics exactly (`tests/test_protocol_v02.py`). The first table below uses Protocol 1.0 (v0.2 rollouts); the legacy tables after it use v0.1 and stay as recorded.

The frozen world never moves the block, so it gives every policy the same score. Its Spearman is undefined: the values printed before v0.8.0 (0.05, -0.38, -0.57) came from the order in which ties were broken. MMRV and the gap still show how far it is from physics.

## Mixed-family track, Protocol 1.0 rollouts (80 start states)

The current protocol: each policy is kept in step with its physics episode when imagination begins (v0.2 rollouts, the rollouts of Fidelity Protocol 1.0), 10 policies (5 Diffusion Policy checkpoints, the scripted planner at noise 0, 0.25 and 0.5, `random`, `hold`), 80 dev start states (200000 to 200079), horizon 150. "Core" leaves out `random` and `hold`. Verdicts compare every (policy, start state) episode as pass or fail at final coverage 0.95: Cohen's kappa, and the share of true successes the model fails. A world model that hands the policy finite-difference velocities should be compared with the finite-difference oracle, not the true-velocity one.

<!-- leaderboard:mixed-v1 -->
| World model | Spearman, core ↑ | Spearman, all ↑ | PEE [95% CI] (episodes) | Oracle PEE [95% CI] | MMRV ↓ | Verdict kappa ↑ | False-fail rate ↓ | Clean planner, imagined (true 0.925) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Physics oracle, true velocities (exact ceiling) | 1.00 | 1.00 | 37 [14, >40] | 37 [14, >40] | 0.000 | 0.95 | 0.04 | 0.925 |
| Physics oracle, finite-difference velocities (fair ceiling for pose-predicting models) | 0.93 | 0.96 | 21 [7, >40] | 37 [14, >40] | 0.006 | 0.40 | 0.60 | 0.922 |
| World Model v0, GPU, large dynamics (256 wide), random + 20% expert data (3 seeds) | 0.94 ± 0.04 | 0.97 ± 0.02 | 14 [4, >40] / 9 [2, 19] / 30 [5, >40] | 37 [14, >40] | 0.009 ± 0.008 | 0.22 ± 0.04 | 0.69 ± 0.04 | 0.910 ± 0.007 |
| World Model v0, GPU, large dynamics (256 wide), random data only (2 seeds) | 0.83 ± 0.03 | 0.92 ± 0.02 | 5 [2, 15] / 6 [1, 18] | 37 [14, >40] | 0.029 ± 0.009 | 0.05 ± 0.06 | 0.94 ± 0.03 | 0.804 ± 0.002 |
| World Model v0 from the Fidelity Kit (`world_model/wm.pt`, small dynamics, random data) | 0.81 | 0.89 | 3 [1, 11] | 37 [14, >40] | 0.035 | 0.02 | 0.97 | 0.761 |
<!-- /leaderboard -->

### Ensemble of 3 training seeds (not ranked against the single models above)

An ensemble is a different kind of entry: it averages the imagined scores of three independently trained models per start state (`scripts/ensemble_result.py`), so it uses three times the training and imagination. It is listed here on its own, with the same columns and start states and the two physics-oracle rows as reference, and is not ranked against single-model rows.

<!-- leaderboard:mixed-v1-ensemble -->
| World model | Spearman, core ↑ | Spearman, all ↑ | PEE [95% CI] (episodes) | Oracle PEE [95% CI] | MMRV ↓ | Verdict kappa ↑ | False-fail rate ↓ | Clean planner, imagined (true 0.925) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Physics oracle, true velocities (exact ceiling) | 1.00 | 1.00 | 37 [14, >40] | 37 [14, >40] | 0.000 | 0.95 | 0.04 | 0.925 |
| Physics oracle, finite-difference velocities (fair ceiling for pose-predicting models) | 0.93 | 0.96 | 21 [7, >40] | 37 [14, >40] | 0.006 | 0.40 | 0.60 | 0.922 |
| Ensemble of 3 training seeds: World Model v0, GPU, large dynamics (256 wide), random + 20% expert data (imagined scores averaged per start state) | 0.90 | 0.95 | 19 [6, >40] | 37 [14, >40] | 0.018 | 0.31 | 0.71 | 0.910 |
<!-- /leaderboard -->

## Policy families (`mixed-large` track, Protocol 1.0, 30 start states)

Twenty policies from four families: six Diffusion Policy checkpoints, the scripted planner at noise 0 to 0.75, the planner with four noise schedules, and shooting MPC at four budgets, plus `random` and `hold`. Per family: the mean imagined minus true final coverage (negative = the model under-rates that family), and the Spearman over the other families' policies when this family is left out. Brackets are 95% start-state bootstrap intervals; references are left out. Not a ranking table: one seed per model. Generated by `scripts/make_family_table.py` from the result files.

<!-- families:mixed-large -->
| World model (run) | Spearman, 18 policies | Diffusion Policy: bias / without it | planner: bias / without it | scheduled-noise planner: bias / without it | shooting MPC: bias / without it |
| --- | --- | --- | --- | --- | --- |
| Physics oracle, finite-difference velocities (89h) | 0.99 [0.95, 0.99] | -0.041 / 1.00 [0.95, 1.00] | -0.011 / 0.98 [0.93, 0.99] | +0.001 / 0.99 [0.93, 1.00] | +0.011 / 0.98 [0.90, 0.99] |
| World Model v0, large dynamics, random + 20% expert data (seed 0) (89j) | 0.99 [0.96, 1.00] | +0.004 / 0.99 [0.94, 1.00] | -0.019 / 0.99 [0.95, 1.00] | -0.024 / 0.99 [0.95, 1.00] | -0.087 / 0.99 [0.93, 0.99] |
| World Model v0 from the Fidelity Kit (small dynamics, random data) (89i) | 0.98 [0.93, 0.98] | -0.052 / 0.99 [0.92, 0.99] | -0.102 / 0.99 [0.94, 0.99] | -0.095 / 0.96 [0.89, 0.98] | -0.099 / 0.96 [0.86, 0.96] |
<!-- /families -->

## Legacy tables (Protocol v0.1)

The tables below were scored under v0.1 and stay as recorded; they are kept for the paper and for comparison with older submissions. New submissions use Protocol 1.0.

## GPU track (v0.1, 50 seeds)

Policies: the 10 Diffusion Policy checkpoints in [`clickpclick/modo-fidelity-kit`](https://huggingface.co/clickpclick/modo-fidelity-kit), plus the built-in `random` and `hold` references. Seeds 200000 to 200049, horizon 150.

<!-- leaderboard:gpu -->
| # | World model | Spearman, core ↑ | Spearman, all ↑ | PEE [95% CI] (episodes) | Oracle PEE [95% CI] | MMRV ↓ | Mean abs. coverage gap ↓ | DP replay error 50 / 100 steps (cm) ↓ | Submitted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ref | Physics oracle (privileged upper reference) | 0.65 | 0.80 | – | – | 0.023 | 0.025 | 0.0 / 0.0 | Modo |
| 1 | Modo World Model v0, GPU (`world_model/wm.pt` in the kit is seed 0; 3 dynamics seeds, mean ± std) | 0.61 ± 0.11 | 0.78 ± 0.07 | – | – | 0.033 ± 0.012 | 0.051 ± 0.002 | 2.2 / 4.7 | Modo, 2026-12 |
| ref | Frozen world (lower reference) | undefined | undefined | – | – | 0.180 | 0.577 | 8.0 / 11.7 | Modo |
<!-- /leaderboard -->

The kit's 10 checkpoints are close in quality (true coverage 0.70 to 0.91), so this track tests fine-grained ranking. Even exact physics reorders some of them, because a policy inside any world model observes velocities estimated from consecutive poses and Push-T contact amplifies small differences. Read Spearman and MMRV against the oracle row, and use the coverage gap and replay error to see bias.

## CPU track (v0.1, 20 seeds)

Policies: 10 smaller Diffusion Policy checkpoints (3k to 30k steps, trained on a laptop CPU, wider quality spread) plus `random` and `hold`. Modo's own CPU world models, three dynamics seeds each, mean ± std:

<!-- leaderboard:cpu -->
| World model | Spearman, core ↑ | Spearman, all ↑ | PEE [95% CI] (episodes) | Oracle PEE [95% CI] | MMRV ↓ | Mean abs. coverage gap ↓ | DP replay error 50 / 100 steps (cm) ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Physics oracle (upper reference) | 0.90 | 0.94 | – | – | 0.036 | 0.033 | 0.0 / 0.0 |
| World Model v0, random + 20% expert data | 0.81 ± 0.03 | 0.88 ± 0.02 | – | – | 0.071 ± 0.007 | 0.080 ± 0.012 | 3.5 / 6.4 |
| World Model v0, random data | 0.79 ± 0.03 | 0.87 ± 0.01 | – | – | 0.064 ± 0.009 | 0.125 ± 0.032 | 4.5 / 8.1 |
| Frozen world (lower reference) | undefined | undefined | – | – | 0.304 | 0.397 | 10.1 / 12.7 |
<!-- /leaderboard -->

## Push-L track (second task, v0.1, 20 seeds)

`--env-id ModoPushL-v0`. Policies: 7 Diffusion Policy checkpoints trained on Push-L demos (3k to 21k steps) plus `random` and `hold`. Random-data model: three dynamics seeds, mean ± std; mixed-data model: one run.

<!-- leaderboard:push-l -->
| World model | Spearman, core ↑ | Spearman, all ↑ | PEE [95% CI] (episodes) | Oracle PEE [95% CI] | MMRV ↓ | Mean abs. coverage gap ↓ | DP replay error 50 / 100 steps (cm) ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Physics oracle (upper reference) | 0.96 | 0.98 | – | – | 0.007 | 0.013 | 0.0 / 0.1 |
| World Model v0, random data | 0.87 ± 0.04 | 0.88 ± 0.02 | – | – | 0.064 ± 0.015 | 0.102 ± 0.012 | 5.0 / 10.2 |
| World Model v0, random + 25% expert data | 0.93 | 0.90 | – | – | 0.086 | 0.115 | 4.5 / 10.5 |
| Frozen world (lower reference) | undefined | undefined | – | – | 0.230 | 0.197 | 10.0 / 14.3 |
<!-- /leaderboard -->

## Mixed-family track (GPU, v0.1, 30 seeds)

Policies: 5 kit checkpoints (10k, 30k, 50k, 70k, 90k steps), the scripted planner at eps = 0, 0.25, 0.5, plus `random` and `hold` (10 policies, two families). Run with `--policies ... --expert-eps 0 0.25 0.5 --seeds 30`. Mean ± std over dynamics seeds (Kaggle runs 7 to 10, 15, 16, 18, 23, 30, 32, 35, 40, 46, 64a, 64b and 72). From v0.8.0 Spearman gives tied scores their average rank; three rows moved by 0.01 (see the changelog):

<!-- leaderboard:mixed-family -->
| World model | Spearman, core ↑ | Spearman, all ↑ | PEE [95% CI] (episodes) | Oracle PEE [95% CI] | MMRV ↓ | Mean abs. coverage gap ↓ | Clean planner, imagined (true 0.944) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Physics oracle (upper reference) | 1.00 | 1.00 | – | – | 0.000 | 0.021 | 0.937 |
| World Model v0, GPU, large dynamics (256 wide), random + 20% expert data (3 seeds) | 0.95 ± 0.02 | 0.98 ± 0.01 | – | – | 0.010 ± 0.005 | 0.025 ± 0.002 | 0.925 ± 0.009 |
| World Model v0, GPU, large dynamics (256 wide), random + 40% expert data (3 seeds) | 0.96 ± 0.01 | 0.98 ± 0.01 | – | – | 0.013 ± 0.001 | 0.028 ± 0.003 | 0.945 ± 0.011 |
| World Model v0, GPU, large dynamics (256 wide), random + 80% expert data (2 seeds) | 0.94 ± 0.05 | 0.96 ± 0.03 | 5 [2, >15] / 8 [2, >15] | – | 0.014 ± 0.002 | 0.034 ± 0.003 | 0.935 ± 0.016 |
| World Model v0, GPU, random + 40% expert data (3 seeds) | 0.93 ± 0.06 | 0.96 ± 0.03 | – | – | 0.017 ± 0.010 | 0.035 ± 0.005 | 0.914 ± 0.020 |
| World Model v0, GPU, random + 30% expert data (3 seeds) | 0.91 ± 0.06 | 0.95 ± 0.03 | – | – | 0.020 ± 0.014 | 0.028 ± 0.006 | 0.899 ± 0.014 |
| World Model v0, GPU, random + 60% expert data (3 seeds) | 0.87 ± 0.04 | 0.93 ± 0.02 | – | – | 0.024 ± 0.008 | 0.030 ± 0.006 | 0.937 ± 0.011 |
| World Model v0, GPU, random + 20% expert data (3 seeds) | 0.85 ± 0.02 | 0.93 ± 0.01 | – | – | 0.033 ± 0.004 | 0.034 ± 0.006 | 0.878 ± 0.014 |
| World Model v0, GPU, random + 10% expert data (3 seeds) | 0.83 ± 0.02 | 0.91 ± 0.01 | – | – | 0.033 ± 0.004 | 0.047 ± 0.007 | 0.853 ± 0.018 |
| World Model v0, GPU, large dynamics (256 wide), random + 2% expert data (2 seeds) | 0.86 ± 0.03 | 0.93 ± 0.02 | 5 [2, >15] / 8 [2, >15] | – | 0.018 ± 0.007 | 0.023 ± 0.002 | 0.901 ± 0.006 |
| World Model v0, GPU, random + 2% expert data (2 seeds) | 0.88 ± 0.03 | 0.93 ± 0.03 | 6 [1, >15] / 4 [1, 9] | – | 0.020 ± 0.011 | 0.046 ± 0.013 | 0.850 ± 0.038 |
| World Model v0, GPU, random + 4% expert data (2 seeds) | 0.87 ± 0.05 | 0.93 ± 0.02 | 2 [1, 5] / 5 [1, >15] | – | 0.028 ± 0.000 | 0.049 ± 0.020 | 0.829 ± 0.060 |
| World Model v0, GPU, random + 80% expert data (3 seeds) | 0.80 ± 0.15 | 0.89 ± 0.07 | – | – | 0.035 ± 0.012 | 0.034 ± 0.004 | 0.936 ± 0.010 |
| World Model v0, GPU, large dynamics (256 wide), random data only (2 seeds) | 0.73 ± 0.19 | 0.86 ± 0.09 | – | – | 0.043 ± 0.022 | 0.042 ± 0.011 | 0.814 ± 0.011 |
| World Model v0, GPU, random data (3 seeds) | 0.71 ± 0.13 | 0.85 ± 0.07 | – | – | 0.055 ± 0.014 | 0.052 ± 0.005 | 0.811 ± 0.016 |
<!-- /leaderboard -->

**80 start states (Kaggle runs 68a to 68c).** On the same policies with 80 start states: random + 40% expert data 0.976 for both seeds (as on 30); random + 2% expert data 0.952 (as on 30); random + 4% expert data 0.903 (0.939 on 30); large dynamics with 40% expert data 0.952 and 0.939 (0.988 and 0.976 on 30). The large-model rows above are measured on 30 start states; on 80 the gap to the 128-wide models shrinks.

**Headline model on 80 start states (Kaggle runs 75a to 75c).** Large dynamics with 20% expert data, all three seeds: Spearman 0.976, 0.939 and 0.988 (0.97 ± 0.03), MMRV 0.014, 0.019 and 0.002 (0.012 ± 0.009). The 30-state 0.98 ± 0.01 mostly holds; seed 1 is the weakest on both sets. Seed 0 on 80 other start states (run 78b, `--first-seed 300000`) gives 0.964 [0.879, 1.000], MMRV 0.003; with learned velocities (run 78a) 0.952, MMRV 0.018. Files: `research/results/push_t/fidelity_wm_big_mix20_s{0,1,2}_80seeds_kaggle_run75{a,b,c}.json`.

## Push-L mixed-family track (GPU, v0.1, 30 seeds)

`--env-id ModoPushL-v0`. Policies: 5 Push-L Diffusion Policy checkpoints (20k to 100k steps), the scripted planner at eps = 0, 0.25, 0.5, plus `random` and `hold`. Three dynamics seeds per model, mean ± std (Kaggle runs 17, 21, 33 and 34):

<!-- leaderboard:push-l-mixed -->
| World model | Spearman, core ↑ | Spearman, all ↑ | PEE [95% CI] (episodes) | Oracle PEE [95% CI] | MMRV ↓ | Mean abs. coverage gap ↓ | Clean planner, imagined (true 0.952) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Physics oracle (upper reference) | 0.88 | 0.94 | – | – | 0.013 | 0.029 | 0.907 |
| World Model v0, GPU, random + 20% expert data | 0.97 ± 0.01 | 0.97 ± 0.01 | – | – | 0.016 ± 0.026 | 0.041 ± 0.011 | 0.792 ± 0.029 |
| World Model v0, GPU, random data | 0.90 ± 0.08 | 0.94 ± 0.04 | – | – | 0.036 ± 0.032 | 0.091 ± 0.056 | 0.727 ± 0.116 |
<!-- /leaderboard -->

The oracle scores below the world models here because four of the five Diffusion Policy checkpoints are within about 0.05 coverage of each other, so a second physics run already reorders them; treat the world-model Spearman values as within noise of the oracle. The random-data models' scoring gap varies a lot between seeds (0.03 to 0.14).

## Posts mixed-family track (third task, CPU, v0.1, 30 seeds)

`--env-id ModoPushTPosts-v0`. Policies: 5 posts Diffusion Policy checkpoints (20k to 100k steps), the scripted planner at eps = 0, 0.25, 0.5, plus `random` and `hold`. Two dynamics seeds per model, shown as seed 0 / seed 1 (Kaggle run 28, CPU; models on [`clickpclick/modo-posts-world-models`](https://huggingface.co/clickpclick/modo-posts-world-models)):

<!-- leaderboard:posts -->
| World model | Spearman, core ↑ | Spearman, all ↑ | PEE [95% CI] (episodes) | Oracle PEE [95% CI] | MMRV ↓ | Mean abs. coverage gap ↓ | Clean planner, imagined (true 0.628) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Physics oracle (upper reference) | 0.83 | 0.92 | – | – | 0.021 | 0.029 | 0.591 |
| World Model v0, GPU, random + 20% expert data | 0.48 / 0.24 | 0.73 / 0.61 | – | – | 0.043 / 0.085 | 0.061 / 0.049 | 0.598 / 0.502 |
| World Model v0, GPU, random data | 0.07 / 0.10 | 0.52 / 0.54 | – | – | 0.083 / 0.100 | 0.067 / 0.128 | 0.385 / 0.389 |
<!-- /leaderboard -->

With posts the world models rank the same pool much worse than on Push-T or Push-L (best 0.73 against an oracle of 0.92), and the random-data models score the clean planner about 0.24 coverage below its true value. File: `research/results/posts/fidelity_posts_kaggle_run28.json`.

**Large posts models on 80 start states (Kaggle runs 73a, 73b).** 256-wide dynamics with 20% expert data: Spearman 0.77 [0.52, 0.92] (seed 0) and 0.93 [0.55, 0.96] (seed 1), MMRV 0.067 and 0.014. The two seeds differ more than any gain over the best 128-wide model (0.84 [0.52, 0.95]), so capacity alone does not close the gap to the oracle (0.95) on posts. Files: `research/results/posts/fidelity_wm_posts_big_mix20_s{0,1}_80seeds_kaggle_run73{a,b}.json`.

## Pick-and-place track (`pick_place_v1`, `ModoPickPlace-v1`, 80 start states)

Policies are ranked by success rate; both rollouts stop at the first success. 8 policies (clean expert, expert with 10/25/50% noise, `early_drop`, `push_only`, `random`, `hold`). One seed per world model (Kaggle run 76; repeated on CPU in runs 77a to 77c with identical scores); true success rates come from MuJoCo on the same start states.

| World model | Spearman (95% interval) | MMRV | Mean gap | Clean expert imagined (true 1.00) |
| --- | --- | --- | --- | --- |
| `pp_random_s0`, random play only | 0.28 (0.09 to 0.28) | 0.863 | 0.267 | 0.00 |
| `pp_mix20_s0`, 20% expert | 0.96 (0.96 to 1.00) | 0.000 | 0.098 | 0.76 |
| `pp_big_mix20_s0`, 20% expert, 256-wide | 0.95 (0.94 to 1.00) | 0.000 | 0.039 | 0.96 |

The random-data model almost never imagines a successful place (3 of 640 rollouts, none for the clean expert), so it cannot rank the pickers; on the old progress score the same model ranked best (0.905, runs 74a to 74c). Details: `research/results/pick_place/README.md`.

New entries go on the GPU track, whose policy set is public.

## Outside world models (each in its own Push-T environment)

Meta's pretrained DINO-WM and JEPA-WM ([facebookresearch/jepa-wms](https://github.com/facebookresearch/jepa-wms), CC BY-NC 4.0) run in their own pymunk Push-T, so they cannot use the MuJoCo kit. `benchmarks/external/jepa_wms_pusht.py` applies the same protocol there: 7 policies (planner at noise 0, 0.25, 0.5, 0.75, chase, random, hold), 50 start states, 150 steps, scored by coverage read from the latents with a trained readout. These rows are not comparable with the tracks above.

| World model | Spearman ↑ | MMRV ↓ | Mean abs. coverage gap ↓ | Clean planner, imagined (true 0.436) |
| --- | --- | --- | --- | --- |
| Readout on real frames (upper reference) | 1.00 | 0.000 | | |
| JEPA-WM (`jepa_wm_pusht`) | 1.00 | 0.000 | 0.049 | 0.260 |
| DINO-WM (`dino_wm_pusht`) | 0.96 | 0.003 | 0.047 | 0.299 |

Kaggle runs 69a and 69b. Both rank well but under-rate the best policy, as Modo's own world models do.

## How to submit

1. Implement the two-method interface in [`world_model_api.py`](world_model_api.py): `reset(frames, actions)` takes the first real frames (uint8, 128×128) and returns poses; `step(action)` imagines one 20 ms step for a delta action and returns a pose. Do not set `privileged = True`: only the oracle may read the true state.
2. Download the kit and run the benchmark:

   ```bash
   hf download clickpclick/modo-fidelity-kit --local-dir fidelity_kit
   python benchmarks/fidelity.py --world-model my_package.my_module:MyWorldModel \
       --policies fidelity_kit/policies/dp_pusht_state_step*.pt \
       --seeds 50 --first-seed 200000 --horizon 150 --gt-cache gt_cache --out my_results.json
   ```

   Or, simpler: `pip install "modo-sim[bench]"` and `modo-eval --world-model my_package.my_module:MyWorldModel --track mixed` (or `--track gpu`), which runs the track with the leaderboard settings (Protocol 1.0, horizon 150, dev start states, MuJoCo 4.2.0).
3. Open a pull request that adds the result as `benchmarks/submissions/<your_model>.json` and links your code or checkpoint. The pull request runs `scripts/check_submission.py`, which checks that the file matches a track (policies, start states, protocol, horizon, MuJoCo version) and writes your scores to the job summary. A GitHub issue with the **Leaderboard submission** template still works if you cannot open a pull request.

Rules: keep the default seeds, horizon and protocol. Train on any data you like except rollouts of the kit's policies from the evaluation seeds, and say what you trained on. Entries are ranked by Spearman, with MMRV breaking ties.

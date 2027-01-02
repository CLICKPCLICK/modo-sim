# Benchmark results

## GPU scale (Kaggle runs 1, 2 and 5, v0.1 protocol, 50 seeds)

The GPU world model scored the ten GPU Diffusion Policy checkpoints (10k to 100k training steps) plus the two references, 50 seeds each, with matched actions and both bounds. World model: three dynamics-training seeds on the same autoencoder (seed 0 from run 2, seeds 1 and 2 from run 5), mean ± std:

| Metric | GPU world model | Physics oracle (upper bound) | Frozen world (lower bound) |
| --- | --- | --- | --- |
| Spearman | 0.78 ± 0.07 (0.85, 0.75, 0.73) | 0.80 | undefined (all scores tied) |
| Pearson | 0.995 ± 0.001 | 0.994 | n/a (constant) |
| Mean absolute coverage gap | 0.051 ± 0.002 | **0.025** | 0.577 |
| MMRV (lower is better) | 0.033 ± 0.012 | **0.023** | 0.180 |
| Diffusion Policy replay error, 50 / 100 steps, cm | 2.2 / 4.7 | 0.0 / 0.0 | 8.0 / 11.7 |

**At GPU scale the world model ranks these policies about as well as exact physics does** (Spearman 0.78 ± 0.07 vs 0.80), though with a somewhat higher worst-case rank violation (MMRV 0.033 ± 0.012 vs 0.023). The first training seed alone looked better than physics (Spearman 0.85, MMRV 0.021); the two extra seeds show that was partly luck, which is why every headline number here now comes with seeds. The GPU checkpoints are close to each other (true coverage 0.70 to 0.91), so their order is at the benchmark's noise floor: even physics started from the true state reorders them, because a policy inside a world model observes velocities estimated from poses and Push-T contact amplifies small differences. What still separates the world model from physics is **bias**: it scores good policies about 0.06 coverage too low (0.025 for the oracle), and its replay error on Diffusion Policy states is 2.1 cm after 1 s. Under the earlier v0 protocol (run 1) the same model gave Spearman 0.85, gap 0.049, MMRV 0.021. Files: `research/results/push_t/kaggle_run2_gpu.json`, `research/results/push_t/kaggle_run1_gpu.json`, `research/results/push_t/fidelity_v01_wm_gpu_s{1,2}.json`.

## A second policy family, and both families at once (Kaggle runs 4 and 6)

Every policy above is a Diffusion Policy checkpoint. `--expert-eps` adds a different family: Modo's scripted planner, observing only the (probed) state, with a fraction `eps` of its actions replaced by random ones (eps = 0, 0.1, 0.25, 0.5, 0.75). GPU world model (seed 0), v0.1 protocol:

| Policy pool | Seeds | World model Spearman / MMRV / gap | Oracle Spearman / MMRV / gap |
| --- | --- | --- | --- |
| Expert family + `random`, `hold` (7 policies, run 4) | 30 | 0.96 / 0.001 / 0.076 | 1.00 / 0.000 / 0.010 |
| Both families together (10 DP + 5 expert + 2 references = 17, run 6) | 50 | 0.84 / 0.039 / 0.070 | 0.91 / 0.017 / 0.021 |

![Physics vs world-model coverage per policy, by family](https://raw.githubusercontent.com/CLICKPCLICK/modo-sim/main/research/paper/figures/fig_family_scatter.png)

The same view for six world models across the three tasks (one training seed each; `benchmarks/plot_fidelity_scatter.py`):

![Imagined vs true coverage per policy on six Modo tracks](https://raw.githubusercontent.com/CLICKPCLICK/modo-sim/main/docs/assets/fidelity_scatter.png)

Within the expert family, whose members are far apart in quality, the world model orders everything correctly. **Across families it makes a systematic mistake**: it under-rates the clean expert much more than the Diffusion Policies (0.80 imagined vs 0.95 true, against about 0.07 too low for the Diffusion Policies), so the best policy in physics lands in the middle of the Diffusion Policy pack in imagination. The world model's bias depends on *how* a policy moves, not only on how good it is, which is exactly the failure a world-model evaluator must not have when comparing different algorithms. Files: `research/results/push_t/fidelity_expert_family_*.json`, `research/results/push_t/fidelity_mixed_families_*.json`.

## Does more varied training data fix the family bias? (Kaggle runs 7 and 8)

The same test on a 10-policy mixed pool (5 Diffusion Policy checkpoints, the planner at eps = 0, 0.25, 0.5, `random`, `hold`; 30 start states each), comparing GPU world models whose dynamics saw only random interaction (3 seeds) with ones that also saw 20% scripted-expert episodes (500 of 2,500; 2 seeds):

| World model | Spearman | MMRV | Mean abs. gap | Clean planner, imagined (true 0.944) | Planner-family bias |
| --- | --- | --- | --- | --- | --- |
| Physics oracle | 1.00 | 0.000 | 0.021 | 0.937 | −0.012 |
| Random + 20% expert data | 0.93 ± 0.01 | 0.032 ± 0.004 | 0.032 ± 0.005 | 0.891, 0.863 | −0.025 |
| Random data only | 0.85 ± 0.07 | 0.055 ± 0.014 | 0.052 ± 0.005 | 0.809, 0.796, 0.827 | −0.072 |

**Yes, at GPU scale it does.** Adding expert episodes roughly halves the under-rating of the clean planner (from about −0.13 to −0.07), cuts the scoring gap and MMRV by about 40%, and raises Spearman from 0.84 to 0.92, close to the oracle on this pool. The small CPU models did not show this (above), so the data-coverage effect appears once the model has the capacity to use the extra data. Together with the ensemble result below, this points to the same conclusion: the family bias comes from what the training data covers, not from which random seed was drawn, so the remedy is data and the check is ground truth. The two runs scored the same policies on different machines and their ground-truth coverages differ by up to 0.004; each model's gap is measured against its own run's ground truth. Files: `research/results/push_t/fidelity_datamix_*.json`, summary `research/results/push_t/datamix_family_bias_summary.json` (`benchmarks/compare_family_bias.py`).

## How much expert data? (Kaggle runs 9, 10, 16, 23 and 29)

The same 10-policy pool and protocol, now with dynamics trained on 10% to 80% scripted-expert episodes (2,500 episodes in total). Mean ± sample standard deviation over dynamics seeds; 0% and the first two 20% seeds are the models above:

| Expert share in training | Seeds | Spearman | MMRV | Mean abs. gap | Clean planner, imagined (true 0.944) |
| --- | --- | --- | --- | --- | --- |
| 0% (random only) | 3 | 0.85 ± 0.07 | 0.055 ± 0.014 | 0.052 ± 0.005 | 0.811 |
| 10% | 3 | 0.91 ± 0.01 | 0.033 ± 0.004 | 0.047 ± 0.007 | 0.853 |
| 20% | 3 | 0.93 ± 0.01 | 0.033 ± 0.004 | 0.034 ± 0.006 | 0.878 |
| 30% | 3 | 0.95 ± 0.03 | 0.020 ± 0.014 | 0.028 ± 0.006 | 0.899 |
| 40% | 3 | 0.96 ± 0.03 | 0.017 ± 0.010 | 0.035 ± 0.005 | 0.914 |
| 60% | 3 | 0.93 ± 0.02 | 0.024 ± 0.008 | 0.030 ± 0.006 | 0.937 |
| 80% | 3 | 0.89 ± 0.07 | 0.035 ± 0.012 | 0.034 ± 0.004 | 0.936 |
| Physics oracle | – | 1.00 | 0.000 | 0.021 | 0.937 |

**The ranking peaks at 30% to 40% expert data, then gets worse again.** Ten percent already gives most of the gain over random-only data. Two of the three 40% seeds reach Spearman 0.98 and MMRV 0.011; the third reaches 0.92 and 0.028. The 30% row (Spearman 0.95, MMRV 0.020) is now within noise of 40%. Past 40%, the clean planner's score keeps getting more accurate (0.937 at 60% and 0.936 at 80%, against 0.944 in physics), but the ranking does not: one 80% seed falls to Spearman 0.82, and the mean at 80% (0.89) is back near the 10% row. The bias flips sign along the way. With little expert data the world model under-rates every family; with 60% and 80% it over-rates the Diffusion Policy checkpoints by about 0.04 to 0.06 coverage (`research/results/push_t/dose_family_bias_summary.json`), so their order against each other and against the planner breaks. More data of one kind fixes that kind's score and moves the error to the others. Seed-to-seed spread is as large as the differences between neighbouring rows, so read the shape of the curve, not single points. Files: `research/results/push_t/fidelity_dose_wm_*.json`, summary `research/results/push_t/expert_dose_response_summary.json`, per-family bias `research/results/push_t/dose_family_bias_summary.json`.

**A larger dynamics network does as well with less expert data (Kaggle runs 15 and 18).** A world model with a 256-wide dynamics network scores Spearman 0.98 ± 0.01 and MMRV 0.010 ± 0.005 with 20% expert data over three training seeds (0.96, 0.99 and 0.98; MMRV 0.004, 0.014 and 0.011; Kaggle runs 15, 32 and 35), and 0.96 and 0.012 with 40% (one seed). With 20% expert data the large model matches the best small models trained on 40% (Spearman 0.98 on two of three seeds), so the lead from the first seed holds. Its family bias stays small: it over-rates the Diffusion Policy checkpoints by 0.027 ± 0.010 coverage and the scripted planner family by 0.007 ± 0.005, and scores the clean planner at 0.925 ± 0.009 against 0.944 in physics. Capacity alone does not do this (Kaggle run 30): the same large network trained on random interaction only scores Spearman 0.79 and 0.93 (MMRV 0.059 and 0.028) for two seeds, in the range of the small random-only models, and under-rates the clean planner (0.81 and 0.82 against 0.94). The larger network helps when it also sees expert data. Files: `research/results/push_t/fidelity_capacity_wm_big_*.json`.

## LeRobot's own Diffusion Policy on Modo (Kaggle run 3)

LeRobot's Diffusion Policy (`--policy.type=diffusion`, 128×128 pixels plus pusher position, 2-frame history, 40k steps at batch 64 on one T4) trained on [`clickpclick/modo-pusht-expert-lerobot-pixels`](https://huggingface.co/datasets/clickpclick/modo-pusht-expert-lerobot-pixels) and evaluated through the EnvHub Space with `lerobot-eval` reaches **68% success (34 of 50 episodes, 95% CI 54 to 79%)**. Our own state-based Diffusion Policy reaches 92%; LeRobot's learns from images and sees the block only through the camera. Checkpoint: [`clickpclick/modo-pusht-diffusion`](https://huggingface.co/clickpclick/modo-pusht-diffusion).

## Diffusion decoder: a negative result

The CPU world model's frames blur after about 25 steps, so we trained a 5.1M-parameter conditional diffusion decoder (`modo_sim/neural/diffusion_decoder.py`, 40k steps, 10 DDIM steps) on the GPU world model's latents. On 128 held-out windows it did **not** help: the GPU model's own deterministic decoder is already as sharp as the real frames (image-gradient ratio 1.005 to 1.009, where 1.0 means as sharp as reality), and the diffusion decoder matches that sharpness (1.006 to 1.015) with lower PSNR at short horizons (35.9 vs 44.2 dB on real latents, 33.0 vs 34.4 dB at 10 steps) and equal PSNR at 25 and 50 steps (30.2 vs 30.4, 27.1 vs 27.0 dB). More data and a wider autoencoder removed the blur that motivated it, so World Model v0 keeps its deterministic decoder. The decoder code stays in the repository for future, more uncertain tasks.

## Can a world model tell when it is wrong? (hallucination signals)

`benchmarks/eval_hallucination.py` tests the self-checks proposed by Hansen and Wang (2026) against the true error, which on Modo is free: the T-block position the model predicts is compared with MuJoCo's. Three CPU World Model v0 seeds (same encoder) roll out 256 windows of 50 steps each; the signals are ensemble disagreement (spread of the three seeds' predicted block positions), round-trip error (probe of a latent vs probe of the re-encoded decoded frame) and inverse-action error (a small inverse model's action vs the action given). Results in `research/results/push_t/hallucination_signals_cpu.json`:

| Signal | Held-out random data: Spearman / AUROC (error > 1 cm) | Unseen expert data: Spearman / AUROC |
| --- | --- | --- |
| Ensemble disagreement | 0.57 / 0.77 | **0.69 / 0.84** |
| Round-trip probe error | 0.46 / 0.72 | 0.29 / 0.64 |
| Inverse-action error | 0.04 / 0.53 | -0.03 / 0.49 |

Ensemble disagreement is the useful signal, and it gets *better* on expert data the model never trained on, which is where the model is most wrong (true block error 3.2 cm at 50 steps vs 2.5 cm on random data). Round-trip error helps on familiar data but fades with horizon on unseen data. Inverse-action error says nothing at this scale.

**At GPU scale (Kaggle run 19)** the same test on two three-seed ensembles of the GPU world models (10% and 40% expert data) gives the same order and stronger numbers. Ensemble disagreement reaches AUROC 0.86 and 0.90 on held-out random data and 0.89 and 0.90 on unseen expert data (Spearman 0.65 to 0.76). Round-trip error stays weaker (AUROC 0.68 to 0.79) and inverse-action error stays at chance (0.52 to 0.54). File: `research/results/push_t/hallucination_signals_gpu_ensembles.json`.

Run it on your own models:

```bash
python benchmarks/eval_hallucination.py --models wm_a.pt wm_b.pt wm_c.pt \
    --cache cache_64.npz --expert-data data/hf/pusht_expert --out signals.json
```

## Seed ensembles know which steps are hard, not which scores are wrong

Ensemble disagreement ranks a world model's step-level errors well (above). Two follow-up tests ask the question a user actually has: *can the ensemble tell me when a policy score or a whole evaluation should not be trusted?* Recent work disagrees on this: one study finds that disagreement ranks errors but understates them (Singh, 2026), another that it misses physics changes in frozen-feature world models on Push-T (Khan and Šiljak, 2026). Modo can settle it exactly, because the true error is known.

**Policy scores (Push-L, three CPU dynamics seeds, 12 policies, 20 start states each).** The clean scripted planner scores 0.946 coverage in MuJoCo and 0.338, 0.327 and 0.312 in the three world models: the largest error in the pool (−0.62) with the second-smallest seed spread (0.010). Across the 12 policies, seed spread of the imagined score barely tracks the size of the scoring error (Spearman 0.16), and disagreement on open-loop replays of each policy's own actions tracks it *negatively* (−0.48), even though it tracks the replay error itself (0.85). The planner's actions replay no worse than the Diffusion Policy's (6.6 vs 6.9 to 8.6 cm mean T-block error); its score collapses only when it acts on imagined states. Its one-sigma coverage is 15% (68% if calibrated): the spread is about half the true error. Files: `research/results/push_l/ensemble_score_spread_pushl_cpu.json`, `research/results/push_l/policy_uncertainty_pushl_cpu.json` (`benchmarks/policy_uncertainty.py`).

**Physics changes (Push-T, three CPU seeds, 30 held-out random episodes per world, `benchmarks/dynamics_shift.py`):**

| World | True T-block error at 50 steps | Ensemble spread at 50 steps | Disagreement tells this world from nominal (AUROC) | Disagreement ranks errors inside this world (AUROC, error > 1 cm) |
| --- | --- | --- | --- | --- |
| Nominal | 2.6 cm | 1.22 cm | — | 0.81 |
| Slippery table (friction ×0.3) | 7.2 cm | 1.78 cm | 0.53 | 0.85 |
| Sticky table (friction ×3) | 5.2 cm | 1.34 cm | 0.50 | 0.88 |
| Heavy block (mass ×3) | 3.2 cm | 1.27 cm | 0.50 | 0.83 |
| Dim key light (physics unchanged) | 2.9 cm | 1.32 cm | 0.54 | 0.66 |

A slippery table almost triples the error and a sticky one doubles it, yet disagreement cannot tell either world from the nominal one (AUROC 0.50 to 0.54, chance is 0.5); it still ranks the hard steps *inside* each world. Round-trip error behaves the same. So seeds trained on the same data share the same blind spots: the ensemble measures difficulty within the training world, not distance from it. A score from a learned world model therefore needs a ground-truth check, which is what the Fidelity Benchmark provides. Results: `research/results/push_t/dynamics_shift_cpu.json`.

## Leave one family out, for every stored mixed-family file

Does one policy family make a pool's score? `benchmarks/family_holdout_all.py` runs `benchmarks/family_holdout.py` on every committed result file with per-start-state scores, without new runs. For each file the table gives the pool's Spearman and the Spearman with each family left out, with 95% intervals from start states resampled jointly for all policies (2000 resamples, seed 0). The files fall into two groups. Files with at least three families besides `random` and `hold` are analysed as `family_holdout.py` does by default. In the two-family mixed files (Diffusion Policy and the scripted planner, or Diffusion Policy and behaviour cloning), `random` and `hold` are kept as a third family, "reference". The "without reference" value then shows how much of the score the two anchors carry. Only files the registry marks current are listed. All files are in `research/results/analysis/family_holdout_all.json`. The table is generated; `python benchmarks/family_holdout_all.py --check` fails when it is out of date.

<!-- family-holdout-all -->
**Files with at least three policy families (random and hold left out)** (5 files, registry status current)

| Result file | Task | Start states | Spearman, pool | Spearman without each family |
| --- | --- | --- | --- | --- |
| `push_t/fidelity_oracle_mixed_large_30seeds_p10_kaggle_run89h.json` | ModoPushT-v0 | 30 | 0.99 [0.95, 0.99] | diffusion: 1.00 [0.95, 1.00]; planner: 0.98 [0.93, 0.99]; scheduled: 0.99 [0.93, 1.00]; mpc: 0.98 [0.90, 0.99] |
| `push_t/fidelity_wm_big_mix20_s0_heldout_80seeds_p10_kaggle_run87a.json` | ModoPushT-v0 | 80 | 0.97 [0.91, 0.99] | diffusion: 1.00 [0.94, 1.00]; planner: 0.93 [0.88, 1.00]; cem: 0.95 [0.83, 1.00]; chase: 0.96 [0.88, 1.00] |
| `push_t/fidelity_wm_big_mix20_s0_mixed_large_30seeds_p10_kaggle_run89j.json` | ModoPushT-v0 | 30 | 0.99 [0.96, 1.00] | diffusion: 0.99 [0.94, 1.00]; planner: 0.99 [0.95, 1.00]; scheduled: 0.99 [0.95, 1.00]; mpc: 0.99 [0.93, 0.99] |
| `push_t/fidelity_wm_big_random_s0_heldout_80seeds_p10_kaggle_run87b.json` | ModoPushT-v0 | 80 | 0.95 [0.85, 0.98] | diffusion: 1.00 [0.89, 1.00]; planner: 1.00 [0.90, 1.00]; cem: 0.90 [0.73, 0.97]; chase: 0.93 [0.81, 0.98] |
| `push_t/fidelity_wm_kit_mixed_large_30seeds_p10_kaggle_run89i.json` | ModoPushT-v0 | 30 | 0.98 [0.93, 0.98] | diffusion: 0.99 [0.92, 0.99]; planner: 0.99 [0.94, 0.99]; scheduled: 0.96 [0.89, 0.98]; mpc: 0.96 [0.86, 0.96] |

**Two-family mixed files, random and hold kept as a third family ("reference")** (140 files, registry status current)

| Result file | Task | Start states | Spearman, pool | Spearman without each family |
| --- | --- | --- | --- | --- |
| `contact/fidelity_frozen_contact_ptdp_planner_30seeds_p10_gha51794970282.json` | ModoPushTContact-v0 | 30 | nan | diffusion: nan; planner: nan; reference: nan |
| `contact/fidelity_oracle_contact_ptdp_planner_30seeds_p10_gha51775691840.json` | ModoPushTContact-v0 | 30 | 0.89 [0.80, 0.96] | diffusion: 1.00 [1.00, 1.00]; planner: 0.76 [0.62, 0.92]; reference: 0.84 [0.70, 0.94] |
| `posts/fidelity_frozen_posts_ptdp_planner_30seeds_p10_gha51726305720.json` | ModoPushTPosts-v0 | 30 | nan | diffusion: nan; planner: nan; reference: nan |
| `posts/fidelity_oracle_posts_ptdp_planner_30seeds_p10_gha51726303414.json` | ModoPushTPosts-v0 | 30 | 0.72 [0.52, 0.91] | diffusion: 0.94 [0.94, 1.00]; planner: 0.76 [0.38, 0.93]; reference: 0.59 [0.29, 0.87] |
| `posts/fidelity_wm_posts_big_mix20_s1_mixed_80seeds_p10_kaggle_run89k.json` | ModoPushTPosts-v0 | 80 | 0.94 [0.60, 0.98] | diffusion: 1.00 [0.80, 1.00]; planner: 0.96 [0.57, 1.00]; reference: 0.88 [0.21, 0.95] |
| `posts/fidelity_wm_posts_mix20_s0_ptdp_planner_30seeds_p10_gha51815782938.json` | ModoPushTPosts-v0 | 30 | 0.65 [0.32, 0.80] | diffusion: 1.00 [0.80, 1.00]; planner: 0.85 [0.30, 0.86]; reference: 0.46 [-0.05, 0.69] |
| `posts/fidelity_wm_posts_mix20_s1_ptdp_planner_30seeds_p10_gha51815788804.json` | ModoPushTPosts-v0 | 30 | 0.45 [0.25, 0.79] | diffusion: 0.90 [0.80, 1.00]; planner: 0.47 [0.19, 0.85]; reference: 0.16 [-0.15, 0.69] |
| `posts/fidelity_wm_posts_random_s0_ptdp_planner_30seeds_p10_gha51815794909.json` | ModoPushTPosts-v0 | 30 | 0.41 [0.23, 0.67] | diffusion: 0.80 [0.60, 1.00]; planner: 0.55 [0.26, 0.76]; reference: 0.10 [-0.18, 0.49] |
| `posts/fidelity_wm_posts_random_s1_ptdp_planner_30seeds_p10_gha51815801115.json` | ModoPushTPosts-v0 | 30 | 0.54 [0.24, 0.75] | diffusion: 0.90 [0.60, 1.00]; planner: 0.62 [0.18, 0.83]; reference: 0.29 [-0.17, 0.62] |
| `push_l/fidelity_frozen_pushl_ptdp_planner_30seeds_p10_gha51726301142.json` | ModoPushL-v0 | 30 | nan | diffusion: nan; planner: nan; reference: nan |
| `push_l/fidelity_oracle_pushl_ptdp_planner_30seeds_p10_gha51726298716.json` | ModoPushL-v0 | 30 | 0.88 [0.66, 0.94] | diffusion: 1.00 [0.94, 1.00]; planner: 0.71 [0.23, 0.87]; reference: 0.82 [0.49, 0.90] |
| `push_l/fidelity_pushl_frozen_mixed_30seeds_p10_kaggle_run123a.json` | ModoPushL-v0 | 30 | nan | diffusion: nan; planner: nan; reference: nan |
| `push_l/fidelity_pushl_oracle_mixed_30seeds_p10_kaggle_run123a.json` | ModoPushL-v0 | 30 | 0.92 [0.75, 0.98] | diffusion: 1.00 [1.00, 1.00]; planner: 0.86 [0.61, 0.96]; reference: 0.83 [0.50, 0.95] |
| `push_l/fidelity_pushl_wm_mix20_s0_mixed_30seeds_p10_kaggle_run123b.json` | ModoPushL-v0 | 30 | 0.96 [0.77, 0.98] | diffusion: 0.90 [0.90, 1.00]; planner: 0.89 [0.50, 0.96]; reference: 0.95 [0.57, 0.98] |
| `push_l/fidelity_pushl_wm_mix20_s1_mixed_30seeds_p10_kaggle_run123c.json` | ModoPushL-v0 | 30 | 0.98 [0.77, 0.98] | diffusion: 0.90 [0.90, 1.00]; planner: 0.93 [0.57, 0.96]; reference: 0.98 [0.57, 0.98] |
| `push_l/fidelity_pushl_wm_mix20_s2_mixed_30seeds_p10_kaggle_run123d.json` | ModoPushL-v0 | 30 | 0.81 [0.61, 0.94] | diffusion: 0.90 [0.90, 1.00]; planner: 0.75 [0.39, 0.93]; reference: 0.64 [0.26, 0.90] |
| `push_l/fidelity_pushl_wm_random_s0_mixed_30seeds_p10_kaggle_run123a.json` | ModoPushL-v0 | 30 | 0.89 [0.76, 0.99] | diffusion: 1.00 [0.90, 1.00]; planner: 0.68 [0.39, 0.96]; reference: 0.79 [0.55, 0.98] |
| `push_l/fidelity_pushl_wm_random_s1_mixed_30seeds_p10_kaggle_run123b.json` | ModoPushL-v0 | 30 | 0.84 [0.58, 0.94] | diffusion: 0.90 [0.90, 1.00]; planner: 0.64 [0.32, 0.93]; reference: 0.71 [0.17, 0.90] |
| `push_l/fidelity_pushl_wm_random_s2_mixed_30seeds_p10_kaggle_run123c.json` | ModoPushL-v0 | 30 | 0.93 [0.62, 0.98] | diffusion: 1.00 [0.80, 1.00]; planner: 0.82 [0.39, 1.00]; reference: 0.86 [0.29, 0.95] |
| `push_t/action_chunking_exec16_kit_mixed_30seeds_kaggle_run106e.json` | ModoPushT-v0 | 30 | 0.93 [0.72, 0.98] | diffusion: 0.90 [0.80, 1.00]; planner: 0.93 [0.71, 1.00]; reference: 0.88 [0.48, 0.98] |
| `push_t/action_chunking_exec1_kit_mixed_30seeds_kaggle_run104b.json` | ModoPushT-v0 | 30 | 0.83 [0.59, 0.95] | diffusion: 0.90 [0.80, 1.00]; planner: 0.86 [0.39, 0.96]; reference: 0.69 [0.21, 0.93] |
| `push_t/action_chunking_exec4_kit_mixed_30seeds_kaggle_run106e.json` | ModoPushT-v0 | 30 | 0.75 [0.62, 0.93] | diffusion: 0.90 [0.80, 1.00]; planner: 0.68 [0.64, 0.96]; reference: 0.52 [0.29, 0.88] |
| `push_t/action_chunking_exec8_kit_mixed_30seeds_kaggle_run106e.json` | ModoPushT-v0 | 30 | 0.92 [0.77, 0.95] | diffusion: 0.90 [0.80, 1.00]; planner: 0.96 [0.79, 1.00]; reference: 0.86 [0.55, 0.93] |
| `push_t/action_chunking_execdefault_kit_mixed_30seeds_kaggle_run104b.json` | ModoPushT-v0 | 30 | 0.92 [0.77, 0.95] | diffusion: 0.90 [0.80, 1.00]; planner: 0.96 [0.79, 1.00]; reference: 0.86 [0.55, 0.93] |
| `push_t/checkpoint_selection_fidelity_ensemble_final_mixed_30seeds_kaggle_run107b.json` | ModoPushT-v0 | 30 | 0.47 [0.35, 0.61] | diffusion: 0.90 [0.80, 1.00]; planner: 0.29 [0.25, 0.64]; reference: -0.02 [-0.29, 0.26] |
| `push_t/checkpoint_selection_fidelity_ensemble_step1000_mixed_30seeds_kaggle_run107b.json` | ModoPushT-v0 | 30 | 0.36 [0.18, 0.68] | diffusion: 0.70 [0.50, 0.90]; planner: 0.79 [0.46, 1.00]; reference: -0.26 [-0.62, 0.38] |
| `push_t/checkpoint_selection_fidelity_ensemble_step2000_mixed_30seeds_kaggle_run107b.json` | ModoPushT-v0 | 30 | 0.45 [0.24, 0.71] | diffusion: 0.70 [0.60, 0.90]; planner: 0.89 [0.46, 0.96]; reference: -0.07 [-0.50, 0.43] |
| `push_t/checkpoint_selection_fidelity_ensemble_step3000_mixed_30seeds_kaggle_run107b.json` | ModoPushT-v0 | 30 | 0.45 [0.38, 0.70] | diffusion: 0.90 [0.80, 1.00]; planner: 0.32 [0.29, 0.71]; reference: -0.05 [-0.19, 0.43] |
| `push_t/checkpoint_selection_fidelity_ensemble_step4000_mixed_30seeds_kaggle_run107b.json` | ModoPushT-v0 | 30 | 0.44 [0.39, 0.71] | diffusion: 0.90 [0.80, 1.00]; planner: 0.29 [0.25, 0.86]; reference: -0.07 [-0.17, 0.45] |
| `push_t/cross_embodiment_kit_armpusht_30seeds_kaggle_run103d.json` | ModoArmPushT-v0 | 30 | 0.86 [0.50, 0.92] | diffusion: 0.60 [0.60, 0.90]; planner: 0.93 [0.59, 0.95]; reference: 0.80 [0.24, 0.88] |
| `push_t/cross_embodiment_kit_pusht_30seeds_kaggle_run103d.json` | ModoPushT-v0 | 30 | 0.87 [0.64, 0.94] | diffusion: 0.90 [0.80, 1.00]; planner: 0.92 [0.62, 0.97]; reference: 0.80 [0.46, 0.92] |
| `push_t/fidelity_bc_pool_kit_30seeds_kaggle_run100a.json` | ModoPushT-v0 | 30 | 0.95 [0.87, 0.99] | bc: 0.80 [0.80, 1.00]; planner: 0.90 [0.81, 0.98]; reference: 0.98 [0.83, 1.00] |
| `push_t/fidelity_bc_pool_oracle_30seeds_kaggle_run100a.json` | ModoPushT-v0 | 30 | 0.98 [0.88, 1.00] | bc: 1.00 [1.00, 1.00]; planner: 0.98 [0.81, 1.00]; reference: 0.95 [0.81, 1.00] |
| `push_t/fidelity_bc_pool_wm_big_mix20_s0_30seeds_kaggle_run102f.json` | ModoPushT-v0 | 30 | 0.96 [0.88, 1.00] | bc: 1.00 [0.80, 1.00]; planner: 0.98 [0.81, 1.00]; reference: 0.93 [0.81, 1.00] |
| `push_t/fidelity_bc_pool_wm_big_mix20_s1_30seeds_kaggle_run102f.json` | ModoPushT-v0 | 30 | 0.96 [0.89, 1.00] | bc: 1.00 [0.80, 1.00]; planner: 0.98 [0.83, 1.00]; reference: 0.93 [0.81, 1.00] |
| `push_t/fidelity_bc_pool_wm_big_mix20_s2_30seeds_kaggle_run102f.json` | ModoPushT-v0 | 30 | 0.98 [0.90, 1.00] | bc: 1.00 [0.80, 1.00]; planner: 0.98 [0.83, 1.00]; reference: 0.95 [0.83, 1.00] |
| `push_t/fidelity_oracle_mixed_30seeds_repeats8_kaggle_run106a.json` | ModoPushT-v0 | 30 | 0.98 [0.87, 0.99] | diffusion: 1.00 [1.00, 1.00]; planner: 0.96 [0.82, 1.00]; reference: 0.95 [0.74, 0.98] |
| `push_t/fidelity_oracle_mixed_80seeds_p10_controller_velocity_kaggle_run91d.json` | ModoPushT-v0 | 80 | 0.96 [0.92, 1.00] | diffusion: 1.00 [1.00, 1.00]; planner: 0.89 [0.86, 1.00]; reference: 0.93 [0.83, 1.00] |
| `push_t/fidelity_oracle_mixed_80seeds_p10_diff_velocity_paired_kaggle_run92a.json` | ModoPushT-v0 | 80 | 0.96 [0.89, 1.00] | diffusion: 1.00 [1.00, 1.00]; planner: 0.96 [0.86, 1.00]; reference: 0.93 [0.79, 1.00] |
| `push_t/fidelity_oracle_mixed_80seeds_p10_test_kaggle_run89b.json` | ModoPushT-v0 | 80 | 0.96 [0.88, 1.00] | diffusion: 1.00 [1.00, 1.00]; planner: 1.00 [0.86, 1.00]; reference: 0.93 [0.76, 1.00] |
| `push_t/fidelity_oracle_noisy_velocity_mixed_80seeds_p10_kaggle_run93c.json` | ModoPushT-v0 | 80 | 0.96 [0.90, 1.00] | diffusion: 1.00 [1.00, 1.00]; planner: 0.89 [0.86, 1.00]; reference: 0.93 [0.81, 1.00] |
| `push_t/fidelity_oracle_noisy_velocity_x0.5_mixed_80seeds_p10_kaggle_run100b.json` | ModoPushT-v0 | 80 | 0.95 [0.90, 1.00] | diffusion: 1.00 [1.00, 1.00]; planner: 0.86 [0.86, 1.00]; reference: 0.90 [0.81, 1.00] |
| `push_t/fidelity_oracle_noisy_velocity_x1_mixed_80seeds_p10_kaggle_run100b.json` | ModoPushT-v0 | 80 | 0.96 [0.90, 1.00] | diffusion: 1.00 [1.00, 1.00]; planner: 0.89 [0.86, 1.00]; reference: 0.93 [0.81, 1.00] |
| `push_t/fidelity_oracle_noisy_velocity_x2_mixed_80seeds_p10_kaggle_run100b.json` | ModoPushT-v0 | 80 | 0.93 [0.83, 0.96] | diffusion: 1.00 [1.00, 1.00]; planner: 1.00 [0.75, 1.00]; reference: 0.86 [0.67, 0.93] |
| `push_t/fidelity_oracle_noisyvel0003_mixed_30seeds_repeats8_kaggle_run116a.json` | ModoPushT-v0 | 30 | 0.99 [0.93, 1.00] | diffusion: 1.00 [1.00, 1.00]; planner: 0.96 [0.86, 1.00]; reference: 0.98 [0.86, 1.00] |
| `push_t/fidelity_oracle_noisyvel001_mixed_30seeds_repeats8_kaggle_run106c.json` | ModoPushT-v0 | 30 | 1.00 [0.94, 1.00] | diffusion: 1.00 [1.00, 1.00]; planner: 1.00 [0.86, 1.00]; reference: 1.00 [0.88, 1.00] |
| `push_t/fidelity_oracle_noisyvel003_mixed_30seeds_repeats8_kaggle_run116b.json` | ModoPushT-v0 | 30 | 1.00 [0.93, 1.00] | diffusion: 1.00 [1.00, 1.00]; planner: 1.00 [0.86, 1.00]; reference: 1.00 [0.86, 1.00] |
| `push_t/fidelity_oracle_truevel_mixed_30seeds_repeats8_kaggle_run106b.json` | ModoPushT-v0 | 30 | 0.99 [0.96, 1.00] | diffusion: 1.00 [1.00, 1.00]; planner: 0.96 [0.89, 1.00]; reference: 0.98 [0.93, 1.00] |
| `push_t/fidelity_oracle_velocity_block_mixed_80seeds_p10_kaggle_run98a.json` | ModoPushT-v0 | 80 | 0.96 [0.90, 1.00] | diffusion: 1.00 [1.00, 1.00]; planner: 0.96 [0.86, 1.00]; reference: 0.93 [0.81, 1.00] |
| `push_t/fidelity_oracle_velocity_both_mixed_80seeds_p10_kaggle_run98a.json` | ModoPushT-v0 | 80 | 1.00 [0.96, 1.00] | diffusion: 1.00 [1.00, 1.00]; planner: 1.00 [0.89, 1.00]; reference: 1.00 [0.93, 1.00] |
| `push_t/fidelity_oracle_velocity_none_mixed_80seeds_p10_kaggle_run98a.json` | ModoPushT-v0 | 80 | 0.96 [0.89, 1.00] | diffusion: 1.00 [1.00, 1.00]; planner: 0.96 [0.86, 1.00]; reference: 0.93 [0.79, 1.00] |
| `push_t/fidelity_oracle_velocity_pusher_mixed_80seeds_p10_kaggle_run98a.json` | ModoPushT-v0 | 80 | 0.96 [0.92, 1.00] | diffusion: 1.00 [1.00, 1.00]; planner: 0.89 [0.86, 1.00]; reference: 0.93 [0.83, 1.00] |
| `push_t/fidelity_ppo_family_kit_mixed_30seeds_kaggle_run96a.json` | ModoPushT-v0 | 30 | 0.94 [0.85, 0.97] | diffusion: 0.88 [0.61, 0.98]; planner: 0.93 [0.76, 0.98]; reference: 0.86 [0.55, 0.93] |
| `push_t/fidelity_ppo_family_oracle_mixed_30seeds_kaggle_run96a.json` | ModoPushT-v0 | 30 | 0.99 [0.94, 0.99] | diffusion: 0.99 [0.87, 1.00]; planner: 0.99 [0.90, 0.99]; reference: 0.95 [0.74, 0.98] |
| `push_t/fidelity_wm_big_mix20_s0_mixed_30seeds_p10_delay0_kaggle_run102h.json` | ModoPushT-v0 | 30 | 0.99 [0.90, 1.00] | diffusion: 1.00 [0.90, 1.00]; planner: 0.96 [0.82, 1.00]; reference: 0.98 [0.83, 1.00] |
| `push_t/fidelity_wm_big_mix20_s0_mixed_30seeds_p10_delay1_kaggle_run102h.json` | ModoPushT-v0 | 30 | 0.95 [0.92, 0.99] | diffusion: 0.90 [0.90, 1.00]; planner: 0.86 [0.75, 0.96]; reference: 0.93 [0.86, 1.00] |
| `push_t/fidelity_wm_big_mix20_s0_mixed_30seeds_p10_delay2_kaggle_run102h.json` | ModoPushT-v0 | 30 | 0.99 [0.92, 1.00] | diffusion: 1.00 [0.70, 1.00]; planner: 0.96 [0.82, 1.00]; reference: 0.98 [0.88, 1.00] |
| `push_t/fidelity_wm_big_mix20_s0_mixed_30seeds_p10_delay4_kaggle_run102h.json` | ModoPushT-v0 | 30 | 0.90 [0.81, 0.98] | diffusion: 0.87 [0.10, 1.00]; planner: 0.74 [0.61, 0.96]; reference: 0.81 [0.74, 0.98] |
| `push_t/fidelity_wm_big_mix20_s0_mixed_30seeds_p10_rate1_kaggle_run102g.json` | ModoPushT-v0 | 30 | 0.99 [0.90, 1.00] | diffusion: 1.00 [0.90, 1.00]; planner: 0.96 [0.82, 1.00]; reference: 0.98 [0.83, 1.00] |
| `push_t/fidelity_wm_big_mix20_s0_mixed_30seeds_p10_rate2_kaggle_run102g.json` | ModoPushT-v0 | 30 | 0.87 [0.78, 0.98] | diffusion: 0.90 [0.80, 1.00]; planner: 0.71 [0.64, 0.96]; reference: 0.76 [0.59, 0.98] |
| `push_t/fidelity_wm_big_mix20_s0_mixed_30seeds_p10_rate5_kaggle_run102g.json` | ModoPushT-v0 | 30 | 0.84 [0.59, 0.96] | diffusion: 0.80 [0.56, 1.00]; planner: 0.93 [0.43, 0.99]; reference: 0.71 [0.21, 0.95] |
| `push_t/fidelity_wm_big_mix20_s0_mixed_80seeds_p10_controller_velocity_kaggle_run91a.json` | ModoPushT-v0 | 80 | 0.96 [0.87, 1.00] | diffusion: 1.00 [0.90, 1.00]; planner: 0.89 [0.82, 1.00]; reference: 0.93 [0.76, 1.00] |
| `push_t/fidelity_wm_big_mix20_s0_mixed_80seeds_p10_kaggle_run121b.json` | ModoPushT-v0 | 80 | 0.96 [0.88, 0.99] | diffusion: 1.00 [0.90, 1.00]; planner: 0.89 [0.82, 1.00]; reference: 0.93 [0.76, 1.00] |
| `push_t/fidelity_wm_big_mix20_s0_mixed_80seeds_p10_test_kaggle_run88b.json` | ModoPushT-v0 | 80 | 0.92 [0.81, 0.99] | diffusion: 1.00 [0.90, 1.00]; planner: 0.96 [0.75, 1.00]; reference: 0.83 [0.62, 0.98] |
| `push_t/fidelity_wm_big_mix20_s0_mixed_difficulty_easy_kaggle_run110a.json` | ModoPushT-v0 | 27 | 0.99 [0.82, 1.00] | diffusion: 1.00 [0.90, 1.00]; planner: 1.00 [0.86, 1.00]; reference: 0.98 [0.64, 1.00] |
| `push_t/fidelity_wm_big_mix20_s0_mixed_difficulty_hard_kaggle_run110c.json` | ModoPushT-v0 | 26 | 0.87 [0.68, 0.95] | diffusion: 1.00 [0.80, 1.00]; planner: 0.82 [0.64, 0.96]; reference: 0.74 [0.40, 0.90] |
| `push_t/fidelity_wm_big_mix20_s0_mixed_difficulty_medium_kaggle_run110b.json` | ModoPushT-v0 | 27 | 0.92 [0.76, 0.98] | diffusion: 1.00 [0.90, 1.00]; planner: 1.00 [0.86, 1.00]; reference: 0.83 [0.55, 0.95] |
| `push_t/fidelity_wm_big_mix20_s1_mixed_30seeds_p10_delay0_kaggle_run102k.json` | ModoPushT-v0 | 30 | 0.93 [0.82, 0.98] | diffusion: 1.00 [0.90, 1.00]; planner: 0.89 [0.75, 1.00]; reference: 0.86 [0.64, 0.95] |
| `push_t/fidelity_wm_big_mix20_s1_mixed_30seeds_p10_delay1_kaggle_run102k.json` | ModoPushT-v0 | 30 | 0.98 [0.92, 1.00] | diffusion: 0.90 [0.90, 1.00]; planner: 0.93 [0.75, 1.00]; reference: 0.98 [0.86, 1.00] |
| `push_t/fidelity_wm_big_mix20_s1_mixed_30seeds_p10_delay2_kaggle_run102k.json` | ModoPushT-v0 | 30 | 1.00 [0.90, 1.00] | diffusion: 1.00 [0.70, 1.00]; planner: 1.00 [0.75, 1.00]; reference: 1.00 [0.83, 1.00] |
| `push_t/fidelity_wm_big_mix20_s1_mixed_30seeds_p10_delay4_kaggle_run102k.json` | ModoPushT-v0 | 30 | 0.88 [0.77, 0.98] | diffusion: 0.97 [0.00, 1.00]; planner: 0.63 [0.54, 0.96]; reference: 0.76 [0.69, 0.98] |
| `push_t/fidelity_wm_big_mix20_s1_mixed_30seeds_p10_rate1_kaggle_run102i.json` | ModoPushT-v0 | 30 | 0.93 [0.82, 0.98] | diffusion: 1.00 [0.90, 1.00]; planner: 0.89 [0.75, 1.00]; reference: 0.86 [0.64, 0.95] |
| `push_t/fidelity_wm_big_mix20_s1_mixed_30seeds_p10_rate2_kaggle_run102i.json` | ModoPushT-v0 | 30 | 0.88 [0.75, 0.98] | diffusion: 0.90 [0.60, 1.00]; planner: 0.75 [0.61, 0.99]; reference: 0.79 [0.52, 0.95] |
| `push_t/fidelity_wm_big_mix20_s1_mixed_30seeds_p10_rate5_kaggle_run102i.json` | ModoPushT-v0 | 30 | 0.88 [0.57, 0.96] | diffusion: 0.80 [0.60, 0.97]; planner: 0.93 [0.50, 0.99]; reference: 0.79 [0.21, 0.95] |
| `push_t/fidelity_wm_big_mix20_s1_mixed_80seeds_p10_controller_velocity_kaggle_run91b.json` | ModoPushT-v0 | 80 | 0.99 [0.91, 1.00] | diffusion: 1.00 [0.90, 1.00]; planner: 0.96 [0.86, 1.00]; reference: 0.98 [0.83, 1.00] |
| `push_t/fidelity_wm_big_mix20_s1_mixed_80seeds_p10_kaggle_run121c.json` | ModoPushT-v0 | 80 | 0.95 [0.83, 0.98] | diffusion: 1.00 [0.90, 1.00]; planner: 0.89 [0.79, 0.96]; reference: 0.90 [0.69, 0.98] |
| `push_t/fidelity_wm_big_mix20_s1_mixed_80seeds_p10_test_kaggle_run88c.json` | ModoPushT-v0 | 80 | 0.92 [0.83, 0.99] | diffusion: 1.00 [0.90, 1.00]; planner: 0.96 [0.82, 1.00]; reference: 0.83 [0.67, 0.98] |
| `push_t/fidelity_wm_big_mix20_s1_mixed_difficulty_easy_kaggle_run111a.json` | ModoPushT-v0 | 27 | 0.95 [0.87, 0.99] | diffusion: 1.00 [1.00, 1.00]; planner: 0.93 [0.75, 1.00]; reference: 0.90 [0.74, 0.98] |
| `push_t/fidelity_wm_big_mix20_s1_mixed_difficulty_hard_kaggle_run111b.json` | ModoPushT-v0 | 26 | 0.90 [0.77, 0.99] | diffusion: 1.00 [0.90, 1.00]; planner: 0.89 [0.74, 1.00]; reference: 0.81 [0.55, 0.98] |
| `push_t/fidelity_wm_big_mix20_s1_mixed_difficulty_medium_kaggle_run113a.json` | ModoPushT-v0 | 27 | 0.87 [0.68, 0.94] | diffusion: 0.90 [0.90, 1.00]; planner: 0.86 [0.61, 0.96]; reference: 0.76 [0.38, 0.90] |
| `push_t/fidelity_wm_big_mix20_s2_mixed_30seeds_p10_rate1_kaggle_run102j.json` | ModoPushT-v0 | 30 | 0.95 [0.83, 0.99] | diffusion: 1.00 [0.90, 1.00]; planner: 0.93 [0.75, 1.00]; reference: 0.90 [0.67, 0.98] |
| `push_t/fidelity_wm_big_mix20_s2_mixed_30seeds_p10_rate2_kaggle_run102j.json` | ModoPushT-v0 | 30 | 0.89 [0.71, 0.98] | diffusion: 0.90 [0.80, 1.00]; planner: 0.71 [0.54, 0.96]; reference: 0.81 [0.43, 0.95] |
| `push_t/fidelity_wm_big_mix20_s2_mixed_30seeds_p10_rate5_kaggle_run102j.json` | ModoPushT-v0 | 30 | 0.76 [0.33, 0.95] | diffusion: 0.80 [-0.10, 1.00]; planner: 0.96 [0.31, 0.99]; reference: 0.55 [0.02, 0.93] |
| `push_t/fidelity_wm_big_mix20_s2_mixed_80seeds_p10_controller_velocity_kaggle_run91c.json` | ModoPushT-v0 | 80 | 0.98 [0.89, 0.99] | diffusion: 1.00 [0.90, 1.00]; planner: 0.96 [0.86, 1.00]; reference: 0.95 [0.81, 0.98] |
| `push_t/fidelity_wm_big_mix20_s2_mixed_80seeds_p10_diff_velocity_paired_kaggle_run92b.json` | ModoPushT-v0 | 80 | 0.99 [0.88, 1.00] | diffusion: 1.00 [0.90, 1.00]; planner: 0.96 [0.79, 1.00]; reference: 0.98 [0.76, 1.00] |
| `push_t/fidelity_wm_big_mix20_s2_mixed_80seeds_p10_kaggle_run121c.json` | ModoPushT-v0 | 80 | 0.99 [0.89, 1.00] | diffusion: 1.00 [0.90, 1.00]; planner: 0.96 [0.82, 1.00]; reference: 0.98 [0.81, 1.00] |
| `push_t/fidelity_wm_big_mix20_s2_mixed_80seeds_p10_test_kaggle_run88d.json` | ModoPushT-v0 | 80 | 0.93 [0.83, 0.99] | diffusion: 1.00 [0.90, 1.00]; planner: 1.00 [0.86, 1.00]; reference: 0.86 [0.69, 0.98] |
| `push_t/fidelity_wm_big_mix20_s2_mixed_difficulty_easy_kaggle_run112a.json` | ModoPushT-v0 | 27 | 0.94 [0.87, 0.99] | diffusion: 1.00 [0.97, 1.00]; planner: 0.93 [0.75, 1.00]; reference: 0.88 [0.74, 0.98] |
| `push_t/fidelity_wm_big_mix20_s2_mixed_difficulty_hard_kaggle_run112b.json` | ModoPushT-v0 | 26 | 0.95 [0.79, 0.99] | diffusion: 1.00 [0.80, 1.00]; planner: 1.00 [0.79, 1.00]; reference: 0.90 [0.62, 0.98] |
| `push_t/fidelity_wm_big_mix20_s2_mixed_difficulty_medium_kaggle_run113b.json` | ModoPushT-v0 | 27 | 0.93 [0.85, 0.99] | diffusion: 0.90 [0.90, 1.00]; planner: 0.93 [0.82, 1.00]; reference: 0.88 [0.71, 0.98] |
| `push_t/fidelity_wm_big_mix40_s0_mixed_80seeds_p10_kaggle_run121d.json` | ModoPushT-v0 | 80 | 0.99 [0.87, 0.99] | diffusion: 1.00 [0.90, 1.00]; planner: 1.00 [0.82, 1.00]; reference: 0.98 [0.76, 1.00] |
| `push_t/fidelity_wm_big_mix40_s1_mixed_80seeds_p10_kaggle_run121d.json` | ModoPushT-v0 | 80 | 0.99 [0.90, 1.00] | diffusion: 1.00 [0.90, 1.00]; planner: 1.00 [0.86, 1.00]; reference: 0.98 [0.81, 1.00] |
| `push_t/fidelity_wm_big_mix40_s2_mixed_80seeds_p10_kaggle_run121e.json` | ModoPushT-v0 | 80 | 1.00 [0.93, 1.00] | diffusion: 1.00 [0.90, 1.00]; planner: 1.00 [0.86, 1.00]; reference: 1.00 [0.86, 1.00] |
| `push_t/fidelity_wm_big_random_s0_mixed_80seeds_p10_kaggle_run121a.json` | ModoPushT-v0 | 80 | 0.93 [0.79, 0.98] | diffusion: 1.00 [0.80, 1.00]; planner: 1.00 [0.86, 1.00]; reference: 0.86 [0.62, 0.95] |
| `push_t/fidelity_wm_big_random_s1_mixed_80seeds_p10_kaggle_run121a.json` | ModoPushT-v0 | 80 | 0.90 [0.76, 0.98] | diffusion: 1.00 [0.80, 1.00]; planner: 0.96 [0.79, 1.00]; reference: 0.81 [0.55, 0.95] |
| `push_t/fidelity_wm_big_random_s2_mixed_80seeds_p10_kaggle_run121b.json` | ModoPushT-v0 | 80 | 0.95 [0.82, 0.98] | diffusion: 1.00 [0.80, 1.00]; planner: 0.96 [0.86, 1.00]; reference: 0.90 [0.67, 0.95] |
| `push_t/fidelity_wm_big_s0_mixed_80seeds_p10_test_kaggle_run89g.json` | ModoPushT-v0 | 80 | 0.82 [0.73, 0.95] | diffusion: 1.00 [0.90, 1.00]; planner: 1.00 [0.86, 1.00]; reference: 0.64 [0.48, 0.90] |
| `push_t/fidelity_wm_expert20_s0_mixed_80seeds_p10_kaggle_run118j.json` | ModoPushT-v0 | 80 | 0.98 [0.87, 0.99] | diffusion: 1.00 [0.90, 1.00]; planner: 0.96 [0.86, 1.00]; reference: 0.95 [0.74, 0.98] |
| `push_t/fidelity_wm_expert20_s1_mixed_80seeds_p10_kaggle_run118j.json` | ModoPushT-v0 | 80 | 0.94 [0.87, 0.99] | diffusion: 1.00 [0.90, 1.00]; planner: 0.86 [0.82, 1.00]; reference: 0.88 [0.74, 0.98] |
| `push_t/fidelity_wm_kit_mixed_10seeds_kaggle_run108e.json` | ModoPushT-v0 | 10 | 0.79 [0.56, 0.92] | diffusion: 0.90 [0.80, 1.00]; planner: 0.82 [0.71, 0.99]; reference: 0.62 [0.17, 0.86] |
| `push_t/fidelity_wm_kit_mixed_30seeds_p10_delay0_kaggle_run101b.json` | ModoPushT-v0 | 30 | 0.92 [0.77, 0.95] | diffusion: 0.90 [0.80, 1.00]; planner: 0.96 [0.79, 1.00]; reference: 0.86 [0.55, 0.93] |
| `push_t/fidelity_wm_kit_mixed_30seeds_p10_delay1_kaggle_run101b.json` | ModoPushT-v0 | 30 | 0.96 [0.89, 1.00] | diffusion: 1.00 [0.80, 1.00]; planner: 0.89 [0.68, 1.00]; reference: 0.93 [0.81, 1.00] |
| `push_t/fidelity_wm_kit_mixed_30seeds_p10_delay2_kaggle_run101b.json` | ModoPushT-v0 | 30 | 0.95 [0.88, 1.00] | diffusion: 1.00 [0.60, 1.00]; planner: 0.86 [0.64, 1.00]; reference: 0.90 [0.79, 1.00] |
| `push_t/fidelity_wm_kit_mixed_30seeds_p10_delay4_kaggle_run101b.json` | ModoPushT-v0 | 30 | 0.77 [0.68, 0.94] | diffusion: -0.56 [-0.90, 0.87]; planner: 0.85 [0.61, 0.96]; reference: 0.83 [0.67, 0.98] |
| `push_t/fidelity_wm_kit_mixed_30seeds_p10_rate1_kaggle_run101a.json` | ModoPushT-v0 | 30 | 0.92 [0.77, 0.95] | diffusion: 0.90 [0.80, 1.00]; planner: 0.96 [0.79, 1.00]; reference: 0.86 [0.55, 0.93] |
| `push_t/fidelity_wm_kit_mixed_30seeds_p10_rate2_kaggle_run101a.json` | ModoPushT-v0 | 30 | 0.78 [0.61, 0.95] | diffusion: 1.00 [0.80, 1.00]; planner: 0.54 [0.32, 0.95]; reference: 0.57 [0.24, 0.90] |
| `push_t/fidelity_wm_kit_mixed_30seeds_p10_rate5_kaggle_run101a.json` | ModoPushT-v0 | 30 | 0.81 [0.33, 0.94] | diffusion: 0.60 [0.20, 1.00]; planner: 0.96 [0.20, 1.00]; reference: 0.69 [-0.07, 0.95] |
| `push_t/fidelity_wm_kit_mixed_30seeds_repeats8_kaggle_run105b.json` | ModoPushT-v0 | 30 | 0.92 [0.77, 0.95] | diffusion: 0.90 [0.80, 1.00]; planner: 0.96 [0.79, 1.00]; reference: 0.86 [0.55, 0.93] |
| `push_t/fidelity_wm_kit_mixed_80seeds_p10_kaggle_run89d.json` | ModoPushT-v0 | 80 | 0.89 [0.70, 0.96] | diffusion: 0.90 [0.80, 1.00]; planner: 0.93 [0.71, 1.00]; reference: 0.81 [0.43, 0.95] |
| `push_t/fidelity_wm_kit_mixed_difficulty_easy_kaggle_run108b.json` | ModoPushT-v0 | 27 | 0.78 [0.61, 0.93] | diffusion: 0.80 [0.80, 1.00]; planner: 0.93 [0.61, 0.96]; reference: 0.60 [0.26, 0.86] |
| `push_t/fidelity_wm_kit_mixed_difficulty_hard_kaggle_run108d.json` | ModoPushT-v0 | 26 | 0.89 [0.67, 0.98] | diffusion: 1.00 [0.80, 1.00]; planner: 0.89 [0.68, 1.00]; reference: 0.79 [0.36, 0.98] |
| `push_t/fidelity_wm_kit_mixed_difficulty_medium_kaggle_run108c.json` | ModoPushT-v0 | 27 | 0.81 [0.59, 0.95] | diffusion: 1.00 [0.90, 1.00]; planner: 0.75 [0.57, 1.00]; reference: 0.62 [0.21, 0.90] |
| `push_t/fidelity_wm_mix10_s0_mixed_80seeds_p10_kaggle_run118b.json` | ModoPushT-v0 | 80 | 0.94 [0.82, 0.99] | diffusion: 1.00 [0.90, 1.00]; planner: 0.89 [0.71, 1.00]; reference: 0.88 [0.64, 0.98] |
| `push_t/fidelity_wm_mix10_s1_mixed_80seeds_p10_kaggle_run118c.json` | ModoPushT-v0 | 80 | 0.93 [0.81, 0.98] | diffusion: 1.00 [0.90, 1.00]; planner: 0.89 [0.79, 1.00]; reference: 0.86 [0.62, 0.98] |
| `push_t/fidelity_wm_mix10_s2_mixed_80seeds_p10_kaggle_run118c.json` | ModoPushT-v0 | 80 | 0.95 [0.83, 0.99] | diffusion: 1.00 [0.90, 1.00]; planner: 0.89 [0.82, 1.00]; reference: 0.90 [0.69, 0.98] |
| `push_t/fidelity_wm_mix20_s2_mixed_80seeds_p10_kaggle_run118b.json` | ModoPushT-v0 | 80 | 0.98 [0.83, 0.99] | diffusion: 1.00 [0.90, 1.00]; planner: 1.00 [0.86, 1.00]; reference: 0.95 [0.69, 0.98] |
| `push_t/fidelity_wm_mix30_s0_mixed_80seeds_p10_kaggle_run118d.json` | ModoPushT-v0 | 80 | 0.98 [0.83, 0.99] | diffusion: 1.00 [0.90, 1.00]; planner: 1.00 [0.86, 1.00]; reference: 0.95 [0.69, 0.98] |
| `push_t/fidelity_wm_mix30_s1_mixed_80seeds_p10_kaggle_run118g.json` | ModoPushT-v0 | 80 | 0.89 [0.81, 0.99] | diffusion: 1.00 [0.90, 1.00]; planner: 0.89 [0.82, 1.00]; reference: 0.79 [0.64, 0.98] |
| `push_t/fidelity_wm_mix30_s2_mixed_80seeds_p10_kaggle_run118g.json` | ModoPushT-v0 | 80 | 0.92 [0.82, 0.99] | diffusion: 1.00 [0.90, 1.00]; planner: 0.96 [0.86, 1.00]; reference: 0.83 [0.64, 0.98] |
| `push_t/fidelity_wm_mix40_s0_mixed_80seeds_p10_kaggle_run118a.json` | ModoPushT-v0 | 80 | 1.00 [0.87, 1.00] | diffusion: 1.00 [0.90, 1.00]; planner: 1.00 [0.82, 1.00]; reference: 1.00 [0.74, 1.00] |
| `push_t/fidelity_wm_mix40_s1_mixed_80seeds_p10_kaggle_run118a.json` | ModoPushT-v0 | 80 | 0.98 [0.83, 0.99] | diffusion: 1.00 [0.90, 1.00]; planner: 0.96 [0.82, 1.00]; reference: 0.95 [0.69, 0.98] |
| `push_t/fidelity_wm_mix40_s2_mixed_80seeds_p10_kaggle_run118d.json` | ModoPushT-v0 | 80 | 0.96 [0.85, 0.99] | diffusion: 1.00 [0.90, 1.00]; planner: 0.96 [0.86, 1.00]; reference: 0.93 [0.71, 0.98] |
| `push_t/fidelity_wm_mix60_s0_mixed_80seeds_p10_kaggle_run118e.json` | ModoPushT-v0 | 80 | 0.98 [0.88, 0.99] | diffusion: 1.00 [0.90, 1.00]; planner: 0.96 [0.86, 1.00]; reference: 0.95 [0.76, 1.00] |
| `push_t/fidelity_wm_mix60_s1_mixed_80seeds_p10_kaggle_run118e.json` | ModoPushT-v0 | 80 | 0.95 [0.84, 0.98] | diffusion: 1.00 [0.90, 1.00]; planner: 0.89 [0.75, 1.00]; reference: 0.90 [0.69, 0.98] |
| `push_t/fidelity_wm_mix60_s2_mixed_80seeds_p10_kaggle_run118h.json` | ModoPushT-v0 | 80 | 0.95 [0.84, 0.99] | diffusion: 1.00 [0.90, 1.00]; planner: 1.00 [0.86, 1.00]; reference: 0.90 [0.69, 0.98] |
| `push_t/fidelity_wm_mix80_s0_mixed_80seeds_p10_kaggle_run118f.json` | ModoPushT-v0 | 80 | 0.98 [0.89, 1.00] | diffusion: 0.90 [0.90, 1.00]; planner: 0.96 [0.82, 1.00]; reference: 0.98 [0.79, 1.00] |
| `push_t/fidelity_wm_mix80_s1_mixed_80seeds_p10_kaggle_run118f.json` | ModoPushT-v0 | 80 | 0.99 [0.87, 0.99] | diffusion: 1.00 [0.90, 1.00]; planner: 1.00 [0.82, 1.00]; reference: 0.98 [0.74, 0.98] |
| `push_t/fidelity_wm_mix80_s2_mixed_80seeds_p10_kaggle_run118h.json` | ModoPushT-v0 | 80 | 0.98 [0.89, 1.00] | diffusion: 0.90 [0.90, 1.00]; planner: 0.93 [0.82, 1.00]; reference: 0.98 [0.79, 1.00] |
| `push_t/fidelity_wm_random_s1_mixed_80seeds_p10_kaggle_run118i.json` | ModoPushT-v0 | 80 | 0.95 [0.75, 0.96] | diffusion: 1.00 [0.80, 1.00]; planner: 1.00 [0.82, 1.00]; reference: 0.90 [0.52, 0.93] |
| `push_t/fidelity_wm_random_s2_mixed_80seeds_p10_kaggle_run118i.json` | ModoPushT-v0 | 80 | 0.94 [0.77, 0.99] | diffusion: 1.00 [0.80, 1.00]; planner: 0.96 [0.79, 1.00]; reference: 0.88 [0.57, 0.98] |
| `push_t/fidelity_wm_tf_mix20_s0_mixed_80seeds_p10_kaggle_run94b.json` | ModoPushT-v0 | 80 | 0.99 [0.90, 1.00] | diffusion: 1.00 [0.90, 1.00]; planner: 1.00 [0.86, 1.00]; reference: 0.98 [0.83, 1.00] |
| `push_t/fidelity_wm_tf_mix20_s1_mixed_80seeds_p10_kaggle_run94b.json` | ModoPushT-v0 | 80 | 0.96 [0.88, 1.00] | diffusion: 1.00 [0.90, 1.00]; planner: 0.89 [0.82, 1.00]; reference: 0.93 [0.76, 1.00] |
| `push_t/fidelity_wm_tf_mix20_s2_mixed_80seeds_p10_kaggle_run94b.json` | ModoPushT-v0 | 80 | 1.00 [0.93, 1.00] | diffusion: 1.00 [0.90, 1.00]; planner: 1.00 [0.86, 1.00]; reference: 1.00 [0.86, 1.00] |
| `push_t/fidelity_wm_xl_mix20_s0_mixed_80seeds_p10_kaggle_run94a.json` | ModoPushT-v0 | 80 | 0.99 [0.87, 1.00] | diffusion: 1.00 [0.90, 1.00]; planner: 0.96 [0.86, 1.00]; reference: 0.98 [0.76, 1.00] |
| `push_t/fidelity_wm_xl_mix20_s1_mixed_80seeds_p10_kaggle_run94a.json` | ModoPushT-v0 | 80 | 0.98 [0.87, 1.00] | diffusion: 1.00 [0.90, 1.00]; planner: 0.96 [0.86, 1.00]; reference: 0.95 [0.74, 1.00] |
| `push_t/fidelity_wm_xl_mix20_s2_mixed_80seeds_p10_kaggle_run94a.json` | ModoPushT-v0 | 80 | 0.99 [0.90, 1.00] | diffusion: 1.00 [0.90, 1.00]; planner: 0.96 [0.86, 1.00]; reference: 0.98 [0.81, 1.00] |
| `push_u/fidelity_frozen_pushu_ptdp_planner_30seeds_p10_gha51775696533.json` | ModoPushU-v0 | 30 | nan | diffusion: nan; planner: nan; reference: nan |
| `push_u/fidelity_oracle_pushu_ptdp_planner_30seeds_p10_gha51755836604.json` | ModoPushU-v0 | 30 | 0.90 [0.72, 0.96] | diffusion: 1.00 [1.00, 1.00]; planner: 0.76 [0.39, 0.90]; reference: 0.85 [0.59, 0.93] |
| `real/protocol_dry_run_full_benchmark_kaggle_run105d.json` | ModoPushT-v0 | 20 | 0.90 [0.83, 0.99] | diffusion: 1.00 [1.00, 1.00]; planner: 0.82 [0.71, 1.00]; reference: 0.81 [0.67, 0.98] |
| `real/protocol_dry_run_full_scored_kaggle_run105d.json` | ModoPushT-v0 | 20 | 0.90 [0.83, 0.99] | diffusion: 1.00 [1.00, 1.00]; planner: 0.82 [0.71, 1.00]; reference: 0.81 [0.67, 0.98] |
<!-- /family-holdout-all -->

## Do different world models make the same scoring mistakes?

`benchmarks/error_agreement.py` takes the models of the `mixed-v1` leaderboard table, which share the same 10 policies and the same 80 physics episodes, and compares their errors (imagined minus true final coverage) pair by pair. It reports the correlation of the policies' mean errors, the correlation of the errors of all 800 episodes, and the share of wrongly ordered policy pairs the two models have in common. Each value has a 95% interval from start states resampled jointly. Pairs are grouped by how the models differ: seed, model size, training data, or against the finite-difference oracle. Correlated errors across seeds point at a cause that more seeds or an ensemble will not remove; uncorrelated ones are noise that averaging should cancel. Values are in `research/results/analysis/error_agreement.json`, made without new runs.

## Cross-task transfer (Kaggle run 96b)

Two Push-T world models, the Fidelity Kit model and `wm_big_mix20_s0`, scored six planner policies (noise 0 to 0.75,
random, hold) on Push-T and on three tasks they were never trained on, with 30 dev start states each
(`research/results/cross_task/`, summary in `cross_task_analysis.json`, made by `benchmarks/cross_task.py`).

| Model | Task | Spearman | Core Spearman | Verdict kappa | False-fail rate |
| --- | --- | --- | --- | --- | --- |
| kit | ModoPushT-v0 | 0.94 | 1.00 | 0.08 | 0.95 |
| kit | ModoPushL-v0 | 0.43 | 0.80 | 0.00 | 1.00 |
| kit | ModoPushTPosts-v0 | 0.94 | 0.80 | 0.00 | 1.00 |
| kit | ModoPushU-v0 | 0.94 | 0.80 | 0.00 | 1.00 |
| wm_big_mix20_s0 | ModoPushT-v0 | 1.00 | 1.00 | 0.44 | 0.55 |
| wm_big_mix20_s0 | ModoPushL-v0 | 0.94 | 1.00 | 0.00 | 1.00 |
| wm_big_mix20_s0 | ModoPushTPosts-v0 | 0.94 | 0.80 | -0.01 | 1.00 |
| wm_big_mix20_s0 | ModoPushU-v0 | 1.00 | 1.00 | 0.00 | 1.00 |

On these six policies the ranking mostly survives a change of task, but the per-episode verdicts do not: on every
unseen task both models fail every episode that physics passes. One run, six policies and 30 start states, so the
Spearman values move in steps of about 0.06.

## A transformer dynamics model (Kaggle run 94b)

Run 94b swaps World Model v0's convolutional dynamics for a transformer (`--dyn-arch transformer`, 256 wide, 8 blocks,
8 heads; one token per latent cell plus an action token). Everything else is as for the headline models: the kit's
autoencoder, 2000 random and 500 expert episodes, three training seeds. Each model was scored with Protocol 1.0 on the
10-policy mixed pool and 80 dev start states, with the finite-difference velocity channel
(`research/results/push_t/fidelity_wm_tf_mix20_s*_mixed_80seeds_p10_kaggle_run94b.json`).

| Model | Seed | Spearman | Core Spearman | Verdict kappa | False-fail rate |
| --- | --- | --- | --- | --- | --- |
| transformer | 0 | 0.99 | 0.98 | 0.24 | 0.65 |
| transformer | 1 | 0.96 | 0.93 | 0.23 | 0.71 |
| transformer | 2 | 1.00 | 1.00 | 0.16 | 0.79 |
| 256-wide conv (run 92b) | 2 | 0.99 | 0.98 | 0.20 | 0.73 |

The only 256-wide convolutional model scored the same way, with the same velocity channel and start states, is seed 2
of run 92b. Against it the transformer ranks the pool about as well and gives the same weak verdicts: a different
dynamics architecture does not remove the false failures. The 512-wide convolutional models of run 94a are scored
below.

## Pick-and-place: how far each episode gets (Kaggle run 97a)

Run 97a re-scored the three stored pick-and-place world models (runs 77c, 80a, 80b; each model's SHA-256 matches the
stored result) on the same 80 start states and recorded the furthest stage every episode reaches (reach, grasp, lift,
carry, place, release) in physics and in imagination
(`research/results/pick_place/fidelity_pp_big_mix20_s*_v1_80seeds_stages_kaggle_run97a.json`). Every success score
matches the stored files exactly.

| Seed | Episodes | Same stage | Imagined further | Imagined shorter |
| --- | --- | --- | --- | --- |
| 0 | 640 | 0.71 | 0.18 | 0.12 |
| 1 | 640 | 0.72 | 0.13 | 0.15 |
| 2 | 640 | 0.73 | 0.14 | 0.13 |

These models rank the eight policies almost perfectly by success (Spearman 0.95 to 1.0), yet about 28% of episodes end
at a different stage in imagination than in physics, with errors in both directions. A correct ranking therefore does
not mean that each episode is imagined correctly.

## Pick-and-place: how far each episode gets (Kaggle run 97a)

Run 97a re-scored the three pick-and-place World Model v1 seeds of runs 77c, 80a and 80b on the same 80 start states
(horizon 100, task v1), now recording each episode's furthest stage (reach, grasp, lift, carry, place, release) in
physics and in imagination (`research/results/pick_place/fidelity_pp_big_mix20_s*_v1_80seeds_stages_kaggle_run97a.json`,
`summary.stage_confusion`). Each model's SHA-256 matches the stored result, and every success score and Spearman value
is identical to the earlier runs, so only the stage records are new.

| Seed | Success Spearman | Same furthest stage | Imagined further | Imagined shorter |
| --- | --- | --- | --- | --- |
| 0 | 0.95 | 0.70 | 0.18 | 0.12 |
| 1 | 1.00 | 0.72 | 0.13 | 0.15 |
| 2 | 1.00 | 0.73 | 0.14 | 0.13 |

Each row covers 640 episodes (8 policies x 80 start states). The models rank the policies almost perfectly by success,
yet in about 28 to 30 percent of episodes the imagined episode stops at a different stage than the physical one, and
the error goes both ways about equally often.

## PPO policy family: no learning on Kaggle (run 96a)

Run 96a trained one PPO agent with the shaped training reward of `modo_sim/bench/ppo_policy.py` (4 environments,
snapshots at 100k, 200k, 400k, 1M and 3M steps) and added the snapshots to the mixed pool, scored by the physics oracle
and by the kit's world model on 30 dev start states
(`research/results/push_t/fidelity_ppo_family_{oracle,kit}_mixed_30seeds_kaggle_run96a.json`). In physics every PPO
snapshot ends at random-policy coverage, 0.10 to 0.12, against 0.12 for random and 0.13 for hold, so this run gives no
PPO family to test: the snapshots only add near-ties at the bottom of the pool. A local CPU run of the same code was
reported to reach about 0.35 coverage after 700k steps; the difference has not been explained yet, so the PPO family
stays out of the headline pool.

## A 512-wide convolutional world model (Kaggle runs 94a, 94c, 94d)

Run 94a trained three World Model v0 seeds with dynamics twice as wide and twice as deep as the headline models
(`--dyn-width 512 --dyn-blocks 8`); it reached Kaggle's 12-hour limit while scoring, so runs 94c and 94d scored the
saved models on CPU. Protocol 1.0, the 10-policy mixed pool, 80 dev start states, finite-difference velocities, the
ground-truth cache of run 91a (`research/results/push_t/fidelity_wm_xl_mix20_s*_mixed_80seeds_p10_kaggle_run94a.json`;
the files keep the `run94a` name because the models are run 94a's).

| Model | Seed | Spearman | Core Spearman | Verdict kappa | False-fail rate |
| --- | --- | --- | --- | --- | --- |
| 512-wide conv | 0 | 0.99 | 0.98 | 0.16 | 0.76 |
| 512-wide conv | 1 | 0.98 | 0.95 | 0.16 | 0.70 |
| 512-wide conv | 2 | 0.99 | 0.98 | 0.22 | 0.68 |

Doubling the dynamics again changes neither picture: the ranking stays near perfect and the verdicts stay weak, as for
the 256-wide models and the transformer of run 94b.

## Velocity 2 x 2 on the physics oracle (Kaggle run 98a)

Run 98a gave the physics oracle's policies the simulator's velocity or the finite-difference estimate separately for the
pusher and for the block (`--world-model oracle-velocity:{none,pusher,block,both}`, issue #374): the mixed pool, 80 dev
start states, the ground-truth cache of run 91d, so all four cells share the same physics episodes
(`research/results/push_t/fidelity_oracle_velocity_*_mixed_80seeds_p10_kaggle_run98a.json`, analysis
`research/results/analysis/velocity_factorial_oracle_kaggle_run98a.json`). The `none` cell reproduces run 92a exactly
(same physics, largest imagined difference 0.0).

| Pusher velocity | Block velocity | Verdict kappa | False-fail rate |
| --- | --- | --- | --- |
| finite difference | finite difference | 0.41 | 0.59 |
| true | finite difference | 0.49 | 0.46 |
| finite difference | true | 0.38 | 0.56 |
| true | true | 0.96 | 0.04 |

Paired effects with 95% intervals over start states (2000 resamples): on kappa, pusher +0.33 [0.25, 0.41], block
+0.22 [0.16, 0.28], interaction +0.50 [0.37, 0.63]. Most of the gain needs both channels at once: making only one of
them exact barely moves the verdicts, and only exact velocities for both remove the false failures. Spearman is 0.96 in
the three cells with any finite difference and 1.00 with both exact. One run on one pool; the oracle's physics is
exact, so this measures the velocity channel alone.

## Push-T behaviour-cloning pool (Kaggle run 100a)

Run 100a trained the behaviour-cloning pool of issue #120: six BC policies from 10, 40 and 160 expert episodes, with
action noise 0 or 0.3 in the training data. They join the expert at noise 0 and 0.5, random and hold, and the pool is
scored with `modo-eval --track bc` by the kit's world model and by the physics oracle on 30 dev start states
(`research/results/push_t/fidelity_bc_pool_{kit,oracle}_30seeds_kaggle_run100a.json`).

| Scorer | Spearman | Core Spearman | Verdict kappa | False-fail rate |
| --- | --- | --- | --- | --- |
| kit world model | 0.95 | 0.98 | 0.10 | 0.94 |
| physics oracle | 0.98 | 0.95 | 0.73 | 0.28 |

In physics, final coverage grows with the number of demonstrations and drops with noisy demonstrations: 0.29, 0.43
and 0.58 at 10, 40 and 160 clean episodes, 0.14, 0.22 and 0.33 with noise. Only the 160-episode policies ever succeed
(1 of 30 start states each). The kit model keeps this order almost exactly, but it fails 17 of the 18 episodes that
physics passes. One run, 30 start states.

## Velocity-noise sweep on the oracle (Kaggle run 100b)

Run 100b scored the mixed pool with the noisy-velocity oracle (`oracle-noisy-velocity:<scale>`, issue #347) at noise
scales 0.5, 1 and 2, with 80 dev start states and the ground-truth cache of run 91d
(`research/results/push_t/fidelity_oracle_noisy_velocity_x{0.5,1,2}_mixed_80seeds_p10_kaggle_run100b.json`). The
scale-1 file has the same values as run 93c (Spearman 0.964, kappa 0.36, false-fail 0.635).

| Noise scale | Spearman | Verdict kappa | False-fail rate |
| --- | --- | --- | --- |
| 0.5 | 0.95 | 0.43 | 0.53 |
| 1 | 0.96 | 0.36 | 0.64 |
| 2 | 0.93 | 0.40 | 0.62 |

Verdict agreement does not fall steadily as the noise grows: half the noise gives a little more agreement, double
the noise about the same as scale 1. The ranking hardly moves. One run per scale.

## Ridge and k-NN state dynamics on the quick tracks (Kaggle run 101d)

Run 101d ran PR #507's commands (issue #431): 1,000 random episodes, ridge and k-NN (k = 8) one-step state models with
block-frame or raw features, each scored by `modo-eval` on the quick (image) and quick-state tracks
(`research/results/push_t/modo_eval_simple_dynamics_*_kaggle_run101d.json`). The quick tracks use 5 policies and 5
start states, so these numbers are a smoke test, not a comparison.

| Model | Features | Spearman, quick | Spearman, quick-state | Verdict kappa |
| --- | --- | --- | --- | --- |
| ridge | raw | 0.90 | 0.90 | 0.00 |
| ridge | block frame | -0.70 | 0.10 | 0.00 |
| k-NN | block frame | 0.90 | 0.90 | 0.00 / -0.04 |
| k-NN | raw | -0.10 | -0.70 | 0.00 |

Two of the four models order the five policies well; none gives usable episode verdicts: every model fails the
episodes that physics passes. Without deep learning, one-step regressors do not hold the block's motion over a
150-step closed loop.

## Control-rate sensitivity (Kaggle run 101a)

Run 101a ran `benchmarks/control_rate.py` (issue #491) with the kit's world model and the mixed pool on 30 dev start
states: policies are asked every 1, 2 or 5 control steps (50, 25 and 10 Hz) and hold their action in between
(`research/results/push_t/control_rate_kit_mixed_30seeds_kaggle_run101a.json`, with the per-rate files
`fidelity_wm_kit_mixed_30seeds_p10_rate{1,2,5}_kaggle_run101a.json`).

| Policy rate | Physics ranking vs 50 Hz (Spearman) | Policies that change rank | World model Spearman |
| --- | --- | --- | --- |
| 50 Hz | 1.00 | 0 | 0.92 |
| 25 Hz | 0.67 | 6 | 0.78 |
| 10 Hz | 0.85 | 8 | 0.81 |

A slower policy rate changes the physics ranking itself, and the world model follows the new ranking less closely
than at 50 Hz. At 25 and 10 Hz almost no episode succeeds in physics, so the verdict scores are not defined there.
One run, the kit model only.

## Direct success predictor (Kaggle run 101c)

Run 101c ran PR #510's full run (issue #493): a logistic regression on the start state and a policy descriptor, fitted
on the physics outcomes of 100 training start states per policy (from 120000), then scored on the headline start
states (`research/results/push_t/direct_success_predictor{,_lopo}_mixed_100seeds_kaggle_run101c.json`). Its rows are
in `docs/benchmark/baselines.md`. Fitted on every policy, it ranks the mixed pool about as well as the headline world
model (Spearman 0.95 against 0.92; core 0.90 against 0.84) and its episode verdicts agree a little more with physics
(kappa 0.29 against 0.23). But it needs 100 physics episodes of each policy it scores: with the policy left out of the
fit, Spearman falls to 0.65 and kappa to 0.03. The world model needs no physics episodes of the policies it ranks.

## TriFinger state world model on the real mixed push data (Kaggle run 102d)

Run 102d repeated run 101e's TriFinger state world model (`training/train_trifinger_dynamics.py`, ensemble of 5,
50,000 steps) on the real mixed push dataset instead of the expert one: 3,200 episodes from policies of different
skill, 2,560 for training and 640 held out
(`research/results/real/trifinger/trifinger_push_state_wm_mixed_eval_kaggle_run102d.json`). Median cube position
error against a cube that does not move: 0.03 against 0.00 cm at 1 step, 0.55 against 0.50 cm at 10 steps, 1.04
against 0.62 cm at 50 steps. As on the expert data (run 101e), the model does not yet beat a still cube on held-out
windows, and the gap at 50 steps is larger here.


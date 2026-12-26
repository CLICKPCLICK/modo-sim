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

## Do different world models make the same scoring mistakes?

`benchmarks/error_agreement.py` takes the models of the `mixed-v1` leaderboard table, which share the same 10 policies and the same 80 physics episodes, and compares their errors (imagined minus true final coverage) pair by pair. It reports the correlation of the policies' mean errors, the correlation of the errors of all 800 episodes, and the share of wrongly ordered policy pairs the two models have in common. Each value has a 95% interval from start states resampled jointly. Pairs are grouped by how the models differ: seed, model size, training data, or against the finite-difference oracle. Correlated errors across seeds point at a cause that more seeds or an ensemble will not remove; uncorrelated ones are noise that averaging should cancel. Values are in `research/results/analysis/error_agreement.json`, made without new runs.

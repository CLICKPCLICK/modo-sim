# Results

Files are grouped by task in subfolders (`push_t/`, `push_l/`, `posts/`, `pick_place/`, `external/`, `real/`, `render/`, `analysis/`). [`registry.json`](registry.json) lists every file with its Kaggle run, protocol and status (current, exploratory, legacy or validation).

Every JSON here is the raw output of one run. The notebook that produced it is in [`research/notebooks/runs/`](../notebooks/runs/) (see the [notebook index](../notebooks/README.md)), and the README or the [website](https://clickpclick.github.io/modo-website/) explains what the numbers mean. File names follow `<experiment>_<world model>_<data>_s<training seed>`.

## Fidelity Benchmark, Push-T GPU track and protocol v0.1

Explained in: README: Fidelity Benchmark; leaderboard GPU and CPU tracks.

- [`fidelity_v01_cpu_frozen.json`](push_t/fidelity_v01_cpu_frozen.json)
- [`fidelity_v01_cpu_mix_s0.json`](push_t/fidelity_v01_cpu_mix_s0.json)
- [`fidelity_v01_cpu_mix_s1.json`](push_t/fidelity_v01_cpu_mix_s1.json)
- [`fidelity_v01_cpu_mix_s2.json`](push_t/fidelity_v01_cpu_mix_s2.json)
- [`fidelity_v01_cpu_oracle.json`](push_t/fidelity_v01_cpu_oracle.json)
- [`fidelity_v01_cpu_rand_s0.json`](push_t/fidelity_v01_cpu_rand_s0.json)
- [`fidelity_v01_cpu_rand_s1.json`](push_t/fidelity_v01_cpu_rand_s1.json)
- [`fidelity_v01_cpu_rand_s2.json`](push_t/fidelity_v01_cpu_rand_s2.json)
- [`fidelity_v01_cpu_summary.json`](push_t/fidelity_v01_cpu_summary.json)
- [`fidelity_v01_wm_gpu_s1.json`](push_t/fidelity_v01_wm_gpu_s1.json)
- [`fidelity_v01_wm_gpu_s2.json`](push_t/fidelity_v01_wm_gpu_s2.json)
- [`fidelity_v0_cpu.json`](push_t/fidelity_v0_cpu.json)
- [`fidelity_v0_cpu_mixed_data.json`](push_t/fidelity_v0_cpu_mixed_data.json)
- [`kaggle_run1_gpu.json`](push_t/kaggle_run1_gpu.json)
- [`kaggle_run2_gpu.json`](push_t/kaggle_run2_gpu.json)

## Policy families and family bias

Explained in: Benchmark results: second policy family, varied training data.

- [`datamix_family_bias_summary.json`](push_t/datamix_family_bias_summary.json)
- [`fidelity_datamix_oracle.json`](push_t/fidelity_datamix_oracle.json)
- [`fidelity_datamix_wm_expert20_s0.json`](push_t/fidelity_datamix_wm_expert20_s0.json)
- [`fidelity_datamix_wm_expert20_s1.json`](push_t/fidelity_datamix_wm_expert20_s1.json)
- [`fidelity_datamix_wm_random_s0.json`](push_t/fidelity_datamix_wm_random_s0.json)
- [`fidelity_datamix_wm_random_s1.json`](push_t/fidelity_datamix_wm_random_s1.json)
- [`fidelity_datamix_wm_random_s2.json`](push_t/fidelity_datamix_wm_random_s2.json)
- [`fidelity_expert_family_frozen.json`](push_t/fidelity_expert_family_frozen.json)
- [`fidelity_expert_family_oracle.json`](push_t/fidelity_expert_family_oracle.json)
- [`fidelity_expert_family_wm_gpu.json`](push_t/fidelity_expert_family_wm_gpu.json)
- [`fidelity_mixed_families_oracle.json`](push_t/fidelity_mixed_families_oracle.json)
- [`fidelity_mixed_families_wm_gpu.json`](push_t/fidelity_mixed_families_wm_gpu.json)
- [`fidelity_bc_family_oracle_true_velocity_kaggle_run57.json`](push_t/fidelity_bc_family_oracle_true_velocity_kaggle_run57.json): run 47's pool scored by the oracle with true velocities; the bias against BC mostly comes from estimated velocities (bc_pusht_ep150 0.67 vs true 0.72; run 47 oracle 0.49). Like run 58 it used commit `ec9c35a` and an older MuJoCo build; some of its physics outcomes differ from later runs on the same start states (up to 0.55 coverage for a BC policy, 0.24 for the expert at 25% noise; run 61a agrees with current code). The file compares the oracle with its own physics run, so its comparison stands, but its per-start-state outcomes should not be paired with another file's.
- [`fidelity_bc_family_oracle_learned_velocity_kaggle_run61a.json`](push_t/fidelity_bc_family_oracle_learned_velocity_kaggle_run61a.json): the same pool, oracle with the learned velocity estimator; recovers BC fully (bc_pusht_ep150 0.70 vs true 0.70), MMRV 0.001.
- [`fidelity_bc_family_wm_learned_velocity_kaggle_run61b.json`](push_t/fidelity_bc_family_wm_learned_velocity_kaggle_run61b.json): kit world model and wm_mix40_s0 with learned velocities; wm_mix40_s0 mean gap 0.057 to 0.039, kit model mean gap unchanged (0.070).
- [`fidelity_gpu_track_oracle_true_velocity_80seeds_kaggle_run60.json`](push_t/fidelity_gpu_track_oracle_true_velocity_80seeds_kaggle_run60.json): GPU track, 80 start states, oracle with true velocities; Spearman 0.86 vs 0.94 with estimated velocities, so the ceiling comes from near-tied checkpoints.
- [`gpu_track_near_ties_analysis.json`](push_t/gpu_track_near_ties_analysis.json): runs 51, 52 and 60 re-scored on policy subsets (`scripts/near_ties.py`, no new rollouts); on well-separated policies both oracles rank perfectly, so the GPU track's ceiling comes from near-tied checkpoints.
- [`targeted_data_wm_training_kaggle_run63.json`](push_t/targeted_data_wm_training_kaggle_run63.json): open-loop evaluation of the 2% and 4% planner-data world models (run 63).
- [`targeted_data_summary_kaggle_run64.json`](push_t/targeted_data_summary_kaggle_run64.json) and the four `fidelity_targeted_wm_mix*_kaggle_run64*.json` files: 2% planner data already lifts Spearman from 0.84 to 0.93 and the planner from 0.81 to 0.85; 4% is no better.
- [`learned_velocity_summary_kaggle_run65.json`](push_t/learned_velocity_summary_kaggle_run65.json) and the eight `fidelity_learned_velocity_*_kaggle_run65*.json` files: learned start velocity (`--velocity learned`) on the 30-seed Push-T track (runs 65a-d). It does not help: the oracle drops from 1.00 to 0.96, and five of six world models score lower than with the default (for example 0.98 to 0.89 and 0.94 to 0.76). The default stays; learned velocity remains an option.

## How much expert data (dose response)

Explained in: Benchmark results: how much expert data?.

- [`dose_family_bias_summary.json`](push_t/dose_family_bias_summary.json)
- [`expert_dose_response_summary.json`](push_t/expert_dose_response_summary.json)
- [`fidelity_dose_wm_mix10_s0.json`](push_t/fidelity_dose_wm_mix10_s0.json)
- [`fidelity_dose_wm_mix10_s1.json`](push_t/fidelity_dose_wm_mix10_s1.json)
- [`fidelity_dose_wm_mix10_s2.json`](push_t/fidelity_dose_wm_mix10_s2.json)
- [`fidelity_dose_wm_mix20_s2.json`](push_t/fidelity_dose_wm_mix20_s2.json)
- [`fidelity_dose_wm_mix30_s0.json`](push_t/fidelity_dose_wm_mix30_s0.json)
- [`fidelity_dose_wm_mix30_s1.json`](push_t/fidelity_dose_wm_mix30_s1.json)
- [`fidelity_dose_wm_mix30_s2.json`](push_t/fidelity_dose_wm_mix30_s2.json)
- [`fidelity_dose_wm_mix40_s0.json`](push_t/fidelity_dose_wm_mix40_s0.json)
- [`fidelity_dose_wm_mix40_s1.json`](push_t/fidelity_dose_wm_mix40_s1.json)
- [`fidelity_dose_wm_mix40_s2.json`](push_t/fidelity_dose_wm_mix40_s2.json)
- [`fidelity_dose_wm_mix60_s0.json`](push_t/fidelity_dose_wm_mix60_s0.json)
- [`fidelity_dose_wm_mix60_s1.json`](push_t/fidelity_dose_wm_mix60_s1.json)
- [`fidelity_dose_wm_mix60_s2.json`](push_t/fidelity_dose_wm_mix60_s2.json)
- [`fidelity_dose_wm_mix80_s0.json`](push_t/fidelity_dose_wm_mix80_s0.json)
- [`fidelity_dose_wm_mix80_s1.json`](push_t/fidelity_dose_wm_mix80_s1.json)
- [`fidelity_dose_wm_mix80_s2.json`](push_t/fidelity_dose_wm_mix80_s2.json)
- [`kaggle_run20_wm_eval.json`](push_t/kaggle_run20_wm_eval.json)
- [`kaggle_run24_wm_eval.json`](push_t/kaggle_run24_wm_eval.json)
- [`world_model_expert_dose_gpu_training.json`](push_t/world_model_expert_dose_gpu_training.json)

## Model capacity (large dynamics network)

Explained in: Leaderboard: 10-policy mixed pool.

- [`fidelity_capacity_wm_big_mix20_s0.json`](push_t/fidelity_capacity_wm_big_mix20_s0.json)
- [`fidelity_capacity_wm_big_mix20_s1.json`](push_t/fidelity_capacity_wm_big_mix20_s1.json)
- [`fidelity_capacity_wm_big_mix20_s2.json`](push_t/fidelity_capacity_wm_big_mix20_s2.json)
- [`fidelity_capacity_wm_big_mix40_s0.json`](push_t/fidelity_capacity_wm_big_mix40_s0.json)
- [`fidelity_capacity_wm_big_mix40_s1.json`](push_t/fidelity_capacity_wm_big_mix40_s1.json), [`fidelity_capacity_wm_big_mix40_s2.json`](push_t/fidelity_capacity_wm_big_mix40_s2.json): seeds 1 and 2 (Kaggle run 40)
- [`fidelity_capacity_wm_big_mix80_s0.json`](push_t/fidelity_capacity_wm_big_mix80_s0.json), [`fidelity_capacity_wm_big_mix80_s1.json`](push_t/fidelity_capacity_wm_big_mix80_s1.json): large model, 80% expert data (Kaggle run 46)
- [`fidelity_capacity_wm_big_random_s0.json`](push_t/fidelity_capacity_wm_big_random_s0.json)
- [`fidelity_capacity_wm_big_random_s1.json`](push_t/fidelity_capacity_wm_big_random_s1.json)
- [`kaggle_run32_wm_eval.json`](push_t/kaggle_run32_wm_eval.json)

## Push-L (second task)

Explained in: Tasks: second task; leaderboard Push-L track.

- [`kaggle_run22_wm_eval.json`](push_t/kaggle_run22_wm_eval.json)
- [`kaggle_run31_wm_eval.json`](push_t/kaggle_run31_wm_eval.json)
- [`diffusion_policy_pushl_cpu_eval.json`](push_l/diffusion_policy_pushl_cpu_eval.json)
- [`ensemble_score_spread_pushl_cpu.json`](push_l/ensemble_score_spread_pushl_cpu.json)
- [`fidelity_pushl_cpu_frozen.json`](push_l/fidelity_pushl_cpu_frozen.json)
- [`fidelity_pushl_cpu_oracle.json`](push_l/fidelity_pushl_cpu_oracle.json)
- [`fidelity_pushl_cpu_wm.json`](push_l/fidelity_pushl_cpu_wm.json)
- [`fidelity_pushl_cpu_wm_mix.json`](push_l/fidelity_pushl_cpu_wm_mix.json)
- [`fidelity_pushl_cpu_wm_s1.json`](push_l/fidelity_pushl_cpu_wm_s1.json)
- [`fidelity_pushl_cpu_wm_s2.json`](push_l/fidelity_pushl_cpu_wm_s2.json)
- [`fidelity_pushl_gpu_oracle.json`](push_l/fidelity_pushl_gpu_oracle.json)
- [`fidelity_pushl_gpu_wm_mix20_s0.json`](push_l/fidelity_pushl_gpu_wm_mix20_s0.json)
- [`fidelity_pushl_gpu_wm_mix20_s1.json`](push_l/fidelity_pushl_gpu_wm_mix20_s1.json)
- `push_l/fidelity_oracle_pushl_ptdp_planner_30seeds_p10_gha51726298716.json`: physics oracle on Push-L, Protocol 1.0, 30 start states, run on a free GitHub Actions runner (workflow `fidelity.yml`, run 51726298716). Pool: the 10 Push-T Diffusion Policy checkpoints of the kit (trained on Push-T, so weak on Push-L: true coverage 0.26 to 0.39), the scripted planner at noise 0, 0.25, 0.5, 0.75, random and hold. Spearman 0.879, core 0.820: with ten policies this close, even physics with finite-difference velocities ranks them only roughly.
- `push_l/fidelity_frozen_pushl_ptdp_planner_30seeds_p10_gha51726301142.json`: the frozen world on the same pool (GitHub Actions run 51726301142); it scores every policy the same, so its correlations are undefined.
- `posts/fidelity_oracle_posts_ptdp_planner_30seeds_p10_gha51726303414.json`: physics oracle on Push-T with posts, Protocol 1.0, 30 start states, run on a free GitHub Actions runner (workflow `fidelity.yml`, run 51726303414). Same pool as the Push-L rows: the 10 Push-T Diffusion Policy checkpoints of the kit (true coverage 0.43 to 0.64 here), the scripted planner at noise 0, 0.25, 0.5, 0.75 (0.62 down to 0.23: the posts block its paths), random and hold. Spearman 0.724, core 0.587: the DP checkpoints and the noise-free planner sit within 0.2 coverage of each other, so finite-difference physics ranks them only roughly.
- `posts/fidelity_wm_posts_{mix20_s0,mix20_s1,random_s0,random_s1}_ptdp_planner_30seeds_p10_gha{51815782938,51815788804,51815794909,51815801115}.json`: the small posts world models of runs 26/27 (Hugging Face `clickpclick/modo-posts-world-models`) on the same posts pool, Protocol 1.0, 30 start states (GitHub Actions). Spearman 0.65 and 0.45 (20% expert data, seeds 0 and 1) and 0.41 and 0.54 (random data, seeds 0 and 1); core 0.46, 0.16, 0.10 and 0.29; kappa about 0 and false-fail rate 1.00 for all four (the models never reach the success threshold). Against the oracle's 0.72 (core 0.59), these small models rank the posts pool poorly whatever their data; the large posts models are run 89f.
- `posts/fidelity_frozen_posts_ptdp_planner_30seeds_p10_gha51726305720.json`: the frozen world on the same posts pool (GitHub Actions run 51726305720); it scores every policy the same, so its correlations are undefined.
- `push_u/fidelity_oracle_pushu_ptdp_planner_30seeds_p10_gha51755836604.json`: physics oracle on Push-U (`ModoPushU-v0`), Protocol 1.0, 30 start states, GitHub Actions run 51755836604, same pool as the Push-L and posts rows (10 Push-T Diffusion Policy checkpoints, true coverage 0.33 to 0.48 on the U; the planner at noise 0 to 0.75, 0.92 down to 0.25; random; hold). Spearman 0.897, core 0.846.
- `push_u/fidelity_frozen_pushu_ptdp_planner_30seeds_p10_gha51775696533.json`: the frozen world on the same Push-U pool (GitHub Actions run 51775696533); correlations undefined.
- `contact/fidelity_oracle_contact_ptdp_planner_30seeds_p10_gha51775691840.json`: physics oracle on the contact-rich Push-T (`ModoPushTContact-v0`, elliptic friction cones and torsional friction), Protocol 1.0, 30 start states, GitHub Actions run 51775691840, same pool as the other tasks' rows (planner 0.95 down to 0.31 with noise). Spearman 0.894, core 0.842.
- `contact/fidelity_frozen_contact_ptdp_planner_30seeds_p10_gha51794970282.json`: the frozen world on the same contact-rich pool (GitHub Actions run 51794970282); correlations undefined.
- [`fidelity_pushl_gpu_wm_mix20_s2.json`](push_l/fidelity_pushl_gpu_wm_mix20_s2.json)
- [`fidelity_pushl_gpu_wm_random_s0.json`](push_l/fidelity_pushl_gpu_wm_random_s0.json)
- [`fidelity_pushl_gpu_wm_random_s1.json`](push_l/fidelity_pushl_gpu_wm_random_s1.json)
- [`fidelity_pushl_gpu_wm_random_s2.json`](push_l/fidelity_pushl_gpu_wm_random_s2.json)
- [`fidelity_pushl_mixed_families_oracle.json`](push_l/fidelity_pushl_mixed_families_oracle.json)
- [`fidelity_pushl_mixed_families_wm.json`](push_l/fidelity_pushl_mixed_families_wm.json)
- [`policy_uncertainty_pushl_cpu.json`](push_l/policy_uncertainty_pushl_cpu.json)
- [`world_model_pushl_cpu_eval.json`](push_l/world_model_pushl_cpu_eval.json)
- [`world_model_pushl_cpu_mixed_data_eval.json`](push_l/world_model_pushl_cpu_mixed_data_eval.json)

## Push-T with posts (third task)

Explained in: Tasks: third task.

- [`posts_datasets_kaggle_run25.json`](posts/posts_datasets_kaggle_run25.json)
- [`posts_policy_and_world_models_seed1_kaggle_run27.json`](posts/posts_policy_and_world_models_seed1_kaggle_run27.json)
- [`posts_world_models_seed0_kaggle_run26b.json`](posts/posts_world_models_seed0_kaggle_run26b.json)
- [`pusht_posts_expert_eval.json`](posts/pusht_posts_expert_eval.json)

## World Model v0 and Phase 2

Explained in: World Model v0; Phase 2 gate.

- [`dynamics_shift_cpu.json`](push_t/dynamics_shift_cpu.json)
- [`dynamics_shift_gpu_kaggle_run44.json`](push_t/dynamics_shift_gpu_kaggle_run44.json): the same test on GPU-scale ensembles (10% and 40% expert data, 3 seeds each); ensemble disagreement still does not notice shifted physics (shift-detection AUROC 0.51–0.56, against 0.58–0.78 for the true error).
- [`fidelity_seed_count_kaggle_run41_42.json`](push_t/fidelity_seed_count_kaggle_run41_42.json): how many start states the mixed-family track needs (80 seeds, runs 41 and 42). At 80 seeds: oracle Spearman 0.96 [0.88, 1.00], kit World Model v0 0.92 [0.72, 0.96]. With 30 seeds the true ranking already agrees with the 80-seed ranking at 0.98 (5th percentile 0.95), and the world model's Spearman averages 0.86 (0.73 to 0.96); with 10 seeds it averages 0.81 (0.64 to 0.95).
- [`fidelity_posts_ci_kaggle_run43.json`](posts/fidelity_posts_ci_kaggle_run43.json): the posts track again, with bootstrap 95% intervals: oracle Spearman 0.93 [0.64, 0.96], 20%-expert world models 0.81 [0.60, 0.93] and 0.70 [0.41, 0.92]. With 30 start states and 10 policies, the intervals overlap.
- [`phase2_policy_in_world_model.json`](push_t/phase2_policy_in_world_model.json)
- [`world_model_v0_cpu_eval.json`](push_t/world_model_v0_cpu_eval.json)
- [`world_model_v0_cpu_mixed_data_eval.json`](push_t/world_model_v0_cpu_mixed_data_eval.json)
- [`world_model_v0_rollouts.gif`](push_t/world_model_v0_rollouts.gif)

## Hallucination signals and uncertainty

Explained in: Benchmark results: can a world model tell when it is wrong?.

- [`hallucination_signals_cpu.json`](push_t/hallucination_signals_cpu.json)
- [`hallucination_signals_gpu_ensembles.json`](push_t/hallucination_signals_gpu_ensembles.json)
- [`episode_verdicts.json`](analysis/episode_verdicts.json): from `benchmarks/verdict_report.py` (existing result files only). Single-episode pass or fail agreement with physics for every result file that keeps per-start-state values. Headline Push-T model, run 75a (protocol v0.1): Spearman 0.98, kappa 0.24, false-fail rate 0.69.
- [`seed_bootstrap_run75.json`](analysis/seed_bootstrap_run75.json): from `benchmarks/seed_bootstrap.py` on runs 75a to 75c. Spearman 0.968 over three world-model seeds, two-level bootstrap 95% interval [0.867, 0.988].
- [`physics_episode_equivalent.json`](analysis/physics_episode_equivalent.json): from `benchmarks/physics_episode_equivalent.py` (existing result files only, 300 random half splits). How many physics episodes per policy a world model's core ranking is worth: the start states are split in two halves, the physics mean on one half is the truth, and the PEE is the smallest number of physics episodes from the other half whose Spearman to the truth reaches the world model's. Push-T mixed pool: headline architecture 14, 9 and 30 (runs 79d, 79e, 83d), 8, 13 and 8 on the locked test states (88b-88d); random-data models 5 and 6 (86a, 86b); kit model 3 (89d); physics oracle with finite-difference velocities 21 (79b) and with true velocities 37 (79a). These estimates are uncertain: over 100 start-state resamples the 95% intervals are 4 to beyond 40 (79d), 2-19 (79e), 5 to beyond 40 (83d), 3 to beyond 40 on the test states (88b-88d), 2-15 and 1-18 (86a, 86b), 1-11 (89d), 7 and 14 to beyond 40 (79b, 79a); `crossing_probability` is the share of resamples where the world model's Spearman is reached at all. Report a PEE as a range, not a single number. The per-start-state correlation of physics and imagined coverage is 0.19-0.52, so combining a few physics episodes with many imagined ones (`metrics.ppi_mean`) saves at most about 30% of the physics episodes on these files. This is an upper bound computed from that correlation; the measured saving is in `ppi_measured.json` below.
- [`ppi_measured.json`](analysis/ppi_measured.json): from `benchmarks/ppi_measured.py` (existing result files only; procedure fixed in advance: cross-fitted lambda, n_paired 5, 10 and 20, 1000 random half splits, 200 start-state resamples for intervals). Measured physics-episode saving of PPI++ (`metrics.ppi_mean`) on held-out start states: each split keeps one half's physics mean as the truth, estimates each policy's mean from the other half with PPI (n paired episodes plus imagined scores on the whole half) or with physics alone, and compares mean squared errors; the saving is 1 - n / (physics-only n with the same error). Push-T mixed pool, 80 start states: the world models save -5% to +10% of the physics episodes (headline seeds 79d, 79e, 83d: 0% to 10%; random-data 86a, 86b: -1% to 6%; kit 89d: -5% to 0%), and most 95% intervals include zero; the finite-difference oracle (79b) saves 10% to 16%. This is well below the 30% upper bound above. The Spearman of the PPI means to the full physics ranking is not higher than physics alone at the same n (for example 0.93 against 0.94 at n = 10).
- [`baselines_table.json`](analysis/baselines_table.json): from `benchmarks/baselines_table.py` (existing result files only, issue #429). The headline world model (runs 88b-88d) next to rollout-free ranking signals (fitted Q evaluation of run 89a, policy action error) against the physics of the 80 locked test start states, with two-level bootstrap intervals over replicates and start states. The table is in `docs/benchmark/baselines.md`.
- [`cross_data_agreement.json`](analysis/cross_data_agreement.json): from `benchmarks/cross_data_agreement.py` (existing result files only). The gap between the scores of random-data and 20%-expert world models, which needs no ground truth, tracks the random-data models' scoring error (Spearman 0.70 on Push-T mixed families, 0.84 on posts; AUROC 0.96 and 0.92 for errors above 0.05), where seed spread does not on Push-T (-0.08). It does not say which of the two models is wrong: on Push-T it does not track the mixed-data models' own, smaller errors (-0.30).

## Speed records

- [`perf_github_runner_gha51953752935.json`](perf/perf_github_runner_gha51953752935.json): `benchmarks/perf.py` on a GitHub-hosted runner (AMD EPYC 7763, pinned to one core, MuJoCo 4.2.0, commit d8bf5c9; workflow "Speed record", run 51953752935). Median over 5 repeats: 3,455 state-only steps/s, 35 steps/s with 128 x 128 images, 45 steps/s for the scripted expert (planning included). The README's 5,700 and 60 come from the development machine, of which no record was kept; this file is the reproducible reference.

## Baselines

Explained in: Baselines.

- [`diffusion_policy_cpu_eval.json`](push_t/diffusion_policy_cpu_eval.json)

## Posts task Fidelity Benchmark

Explained in: leaderboard, posts mixed-family track.

- [`fidelity_posts_kaggle_run28.json`](posts/fidelity_posts_kaggle_run28.json)
- [`fidelity_posts_wm_random_80seeds_kaggle_run55_56.json`](posts/fidelity_posts_wm_random_80seeds_kaggle_run55_56.json): random-data world models, 80 start states; Spearman 0.70 and 0.49.
- [`fidelity_posts_oracle_true_velocity_kaggle_run58.json`](posts/fidelity_posts_oracle_true_velocity_kaggle_run58.json): oracle with true velocities, 30 start states; Spearman 0.92.
- [`fidelity_posts_oracle_true_velocity_80seeds_kaggle_run58_59.json`](posts/fidelity_posts_oracle_true_velocity_80seeds_kaggle_run58_59.json): runs 58, 59a and 59b merged to 80 start states; Spearman 0.95, the same as run 48, and the planner at 25% noise is still over-rated. Run 58 (start states 200000-200039, commit `ec9c35a`) ran with an older MuJoCo build than later runs: its physics outcomes differ from current code in about half of those 40 start states (up to 0.59 coverage), while 59a/59b and runs 73a/73b agree with current code exactly. Each file compares the oracle with its own physics run, so its Spearman and MMRV are unaffected, but its per-start-state physics outcomes should not be paired with another file's.

## Real Push-T dynamics check

Explained in: [`scripts/real2sim/dynamics/README.md`](../../scripts/real2sim/dynamics/README.md). Real pusher paths replayed in Modo's physics and in World Model v0, compared with the real T tracked from the camera; the image twin of the real camera (v1 and v2), the finer calibration, and the sim-to-real pose network with the real arm in the twin (`step_d_*` keys).

- [`real_pusht_dynamics.json`](real/real_pusht_dynamics.json)
- [`real_pusht_episode_outcomes_wm_kaggle_run54b.json`](real/real_pusht_episode_outcomes_wm_kaggle_run54b.json): real episodes ranked on 3 s windows near the pusher; fitted physics Spearman 0.57, world models 0.17 and 0.15.
- [`real_pusht_track_kaggle_run62.json`](real/real_pusht_track_kaggle_run62.json): the real Push-T track; T error after 1 s: world models 2.9 cm, default physics 1.1 cm, fitted physics 0.5 cm.
- [`real_track_all_world_models_kaggle_run66.json`](real/real_track_all_world_models_kaggle_run66.json): all 11 world models on the real Push-T track (run 66). Median block error 1 s ahead is 2.8 to 3.3 cm for every model, against 1.1 cm for Modo physics and 4.2 cm for a block that never moves. Training data barely matters at 1 s; at 3 s the large models with 40-80% expert data are best (3.2 to 3.8 cm vs 4.4 cm for the kit model).

## Real-to-sim and 3D Gaussian splatting (early)

Explained in: Roadmap.

- [`gs_fitted_eval.json`](render/gs_fitted_eval.json)
- [`gs_fitted_vs_mujoco.png`](render/gs_fitted_vs_mujoco.png)
- [`gs_real_t_in_modo.png`](render/gs_real_t_in_modo.png)
- [`gs_vs_mujoco_drift.json`](render/gs_vs_mujoco_drift.json)
- [`real_t_appearance_eval.json`](real/real_t_appearance_eval.json)
- [`real_t_rerender.png`](real/real_t_rerender.png)

## Outside world models (DINO-WM and JEPA-WM)

Explained in: [`benchmarks/external/README.md`](../../benchmarks/external/README.md). Meta's pretrained Push-T world models from facebookresearch/jepa-wms (CC BY-NC 4.0), scored in their own pymunk Push-T environment: 7 policies (planner at noise 0, 0.25, 0.5, 0.75, chase, random, hold), 20 start states, 150 steps. A small readout network reads the block pose from each model's latent.

- [`external/fidelity_dino_wm_pusht_own_env_kaggle_run67a.json`](external/fidelity_dino_wm_pusht_own_env_kaggle_run67a.json): DINO-WM ranks the policies with Spearman 0.89, MMRV 0.004 (0.96 on pose cost). The readout alone on real frames gives 0.96, so most of the remaining error comes from the readout and from three near-tied weak policies (true coverage 0.084 to 0.093). Like Modo's own models, it under-rates the best policy: 0.26 imagined vs 0.52 true coverage.
- [`external/fidelity_jepa_wm_pusht_own_env_kaggle_run67b.json`](external/fidelity_jepa_wm_pusht_own_env_kaggle_run67b.json): JEPA-WM ranks all 7 policies in the true order (Spearman 1.00, MMRV 0.000), and also under-rates the best policy (0.30 vs 0.52).
- `external/readout_*_kaggle_run67*.json`: readout error on held-out real frames, block 8.7 px and 2.8 degrees median for both models.

One seed of 20 start states, 7 policies: the intervals are wide, so these show the benchmark works on outside world models rather than which of the two is better.

With 50 start states (runs 69a, 69b):

- [`external/fidelity_dino_wm_pusht_own_env_50seeds_kaggle_run69a.json`](external/fidelity_dino_wm_pusht_own_env_50seeds_kaggle_run69a.json): DINO-WM, Spearman 0.964, MMRV 0.003, mean gap 0.047.
- [`external/fidelity_jepa_wm_pusht_own_env_50seeds_kaggle_run69b.json`](external/fidelity_jepa_wm_pusht_own_env_50seeds_kaggle_run69b.json): JEPA-WM, Spearman 1.00, MMRV 0.000, mean gap 0.049.
- The readout on real frames ranks all 7 policies correctly in both runs (Spearman 1.00), so the remaining DINO-WM error comes from its imagination.
- Both models under-rate the best policy: the clean planner reaches coverage 0.436, DINO-WM imagines 0.299 and JEPA-WM 0.260. Modo's own world models show the same bias against the planner.
- [`posts_big_world_models_open_loop_kaggle_run71.json`](posts/posts_big_world_models_open_loop_kaggle_run71.json): 256-wide dynamics on the posts task (run 71, two seeds). At the longest evaluated horizon the block error falls from 2.27 and 2.04 cm (128-wide) to 1.68 and 1.83 cm, and it is lower at every horizon. Fidelity Benchmark scores for these models follow in a CPU run.
- `posts/fidelity_wm_posts_big_mix20_s1_mixed_80seeds_p10_kaggle_run89k.json`: the posts task's large mix-20 world model (seed 1, run 71) under Protocol 1.0, 80 dev start states, the 10-policy posts pool (Kaggle run 89k, notebook `research/notebooks/runs/kaggle_run89k_posts_big_mix20_s1_protocol1_cpu.ipynb`): Spearman 0.94 [0.61, 0.98], core pool 0.88, but kappa -0.01 and a false-fail rate of 1.0: on the posts task this model ranks policies but passes none of the episodes that succeed in physics. The matched-protocol run 73b gave Spearman 0.93.

## Headline models on 80 start states (runs 68a-c)

Same mixed-family Push-T track as the 30-seed results (5 kit Diffusion Policy checkpoints, planner at noise 0, 0.25, 0.5; horizon 150), with 80 start states.

- [`fidelity_wm_mix40_s0_80seeds_kaggle_run68a.json`](push_t/fidelity_wm_mix40_s0_80seeds_kaggle_run68a.json), [`..._s1_...`](push_t/fidelity_wm_mix40_s1_80seeds_kaggle_run68a.json): 40% expert data, Spearman 0.976 for both seeds (95% interval 0.88 to 0.99 and 0.87 to 0.99), the same as on 30 start states.
- [`fidelity_wm_big_mix40_s1_80seeds_kaggle_run68b.json`](push_t/fidelity_wm_big_mix40_s1_80seeds_kaggle_run68b.json), [`..._s2_...`](push_t/fidelity_wm_big_mix40_s2_80seeds_kaggle_run68b.json): 256-wide dynamics, 40% expert data: 0.952 and 0.939 (0.988 and 0.976 on 30 start states). With more start states the large models fall back to the level of the 128-wide ones.
- [`fidelity_wm_mix2_s0_80seeds_kaggle_run68c.json`](push_t/fidelity_wm_mix2_s0_80seeds_kaggle_run68c.json), [`fidelity_wm_mix4_s0_80seeds_kaggle_run68c.json`](push_t/fidelity_wm_mix4_s0_80seeds_kaggle_run68c.json): 2% and 4% expert data: 0.952 (as on 30 start states) and 0.903 (0.939 on 30).

## Large world model with 2% expert data (run 72)

- [`fidelity_wm_big_mix2_s0_kaggle_run72.json`](push_t/fidelity_wm_big_mix2_s0_kaggle_run72.json), [`fidelity_wm_big_mix2_s1_kaggle_run72.json`](push_t/fidelity_wm_big_mix2_s1_kaggle_run72.json): 256-wide dynamics on the kit autoencoder with 2% expert data, 30 start states: Spearman 0.915 and 0.939 (128-wide with the same data: 0.952). The larger dynamics network does not help when expert data is this scarce.


- `push_t/fidelity_oracle_true_velocity_mixed_80seeds_v02_kaggle_run79a.json`: physics oracle with true velocities, protocol v0.2, mixed families, 80 start states (Kaggle run 79a). Spearman 1.0, episode kappa 0.95.
- `push_t/fidelity_oracle_mixed_80seeds_matched_kaggle_run79c.json`: physics oracle (finite-difference velocities), protocol v0.1, same policies and starts (run 79c). Spearman 0.96, kappa 0.35.
- `push_t/fidelity_wm_big_mix20_s0_mixed_80seeds_v02_kaggle_run79d.json`: headline world model (large, 20% expert, seed 0) under v0.2 (run 79d). Spearman 0.96, kappa 0.27, false-fail 0.67.
- `push_t/fidelity_oracle_mixed_80seeds_v02_kaggle_run79b.json`: physics oracle (finite-difference velocities) under v0.2, same policies and starts as 79a (run 79b). Spearman 0.96, kappa 0.40: protocol v0.2 alone does not lift the oracle's verdict agreement; true velocities do.
- `push_t/fidelity_oracle_mixed_80seeds_p10_test_kaggle_run89b.json`: the same physics oracle (finite-difference velocities) on the 80 locked test start states of runs 88b-88d, Protocol 1.0 (Kaggle run 89b; logged in `TEST_SEED_LOG.md`). Spearman 0.964, core 0.929, kappa 0.41, false-fail rate 0.54: the oracle's dev result (79b) holds on the test states, so the world models' 0.92-0.93 there sits close to the ceiling.
- `push_t/fidelity_wm_kit_mixed_80seeds_p10_kaggle_run89d.json`: the kit's reference world model (`world_model/wm.pt`, small dynamics, random data) on the mixed pool, Protocol 1.0, 80 dev start states (Kaggle run 89d). Spearman 0.891 (95% interval 0.70 to 0.96), core 0.810, MMRV 0.035; kappa 0.02, false-fail rate 0.97. It imagines the clean planner at 0.761 (true 0.925), below the three best Diffusion Policy checkpoints (0.769 to 0.787), the same family bias as the large random-data models (runs 86a, 86b).
- `push_t/fidelity_wm_big_mix20_s1_mixed_80seeds_v02_kaggle_run79e.json`: headline architecture, seed 1, under v0.2 (run 79e). Spearman 0.95, kappa 0.21.
- `push_t/fidelity_wm_big_random_s0_mixed_80seeds_v02_kaggle_run86a.json`, `push_t/fidelity_wm_big_random_s1_mixed_80seeds_v02_kaggle_run86b.json`: the large world model trained on random data only (seeds 0 and 1) on the mixed pool, 80 start states, protocol v0.2 (Kaggle runs 86a, 86b). Spearman 0.927 and 0.903, MMRV 0.023 and 0.035; both models score the clean planner (true 0.925) at 0.80, below three Diffusion Policies, so the bias against the planner family of random-data models remains under v0.2.
- `push_t/fidelity_wm_big_random_s2_mixed_80seeds_v02_kaggle_run90b.json`: the third random-data seed (seed 2, trained in run 86c) on the same pool and start states, protocol v0.2 (Kaggle run 90b; notebook `research/notebooks/runs/kaggle_run90b_wm_big_random_s2_v02_cpu.ipynb`). Spearman 0.952 (95% interval 0.83 to 0.98), core 0.905, MMRV 0.014; kappa 0.05, false-fail rate 0.94. It imagines the clean planner at 0.807 (true 0.925), below two Diffusion Policy checkpoints (0.831 and 0.844) that are truly worse (0.882 and 0.874), so all three random-data seeds under-rate the planner family.
- `push_t/fidelity_wm_big_s0_mixed_80seeds_p10_test_kaggle_run89g.json`: the random-data large world model of run 86a (seed 0) on the 80 locked test start states of runs 88b-88d, Protocol 1.0 (Kaggle run 89g; logged in `TEST_SEED_LOG.md`). Spearman 0.818 (95% interval 0.73 to 0.95), core 0.643, MMRV 0.035, verdict kappa 0.07, false-fail rate 0.91. The 20%-expert models give 0.92 to 0.93 on the same states, so the gain from expert data holds on the test split.
- `push_t/fidelity_{oracle,wm_kit,wm_big_mix20_s0}_mixed_large_30seeds_p10_kaggle_run89{h,i,j}.json`: the 20-policy `mixed-large` track (six Diffusion Policy checkpoints, the planner at noise 0 to 0.75, the planner with four noise schedules, shooting MPC at four budgets, random, hold), Protocol 1.0, 30 dev start states (Kaggle runs 89h-89j, notebooks `research/notebooks/runs/kaggle_run89{h,i,j}_mixed_large_*_cpu.ipynb`; 89h on commit 533eaac, 89i and 89j on 3d7f617). Spearman: physics oracle 0.99 [0.96, 0.99], kit world model 0.98 [0.94, 0.98], large mix-20 world model seed 0 0.99 [0.96, 0.99]; core pool (18 policies) 0.99, 0.98, 0.99. Verdicts are weak: kappa 0.40, 0.05 and 0.34, false-fail rates 0.61, 0.95 and 0.64. Per-family and leave-one-family-out Spearman: `analysis/family_holdout_mixed_large_run89{h,i,j}.json` (`benchmarks/family_holdout.py`, 2000 start-state resamples); leaving out any family gives 0.96 to 1.00.
- `push_t/chaos_map_pusht_planner_seeds{200000,200015}_15_kaggle_run89{n,o}.json`: how often physics itself does not decide an episode (`benchmarks/chaos_map.py`, Kaggle runs 89n and 89o, notebooks `research/notebooks/runs/kaggle_run89{n,o}_chaos_planner_*_cpu.ipynb`): the scripted planner at noise 0 on dev start states 200000-200029, each run once as drawn and eight more times with the block moved by at most 0.5 mm and turned by at most 0.1 degrees. Success flips between copies in 8 of 15 and 7 of 15 start states (15 of 30; flip rates 0.53 and 0.47), with mean final-coverage spread 0.04 and 0.06. This is a floor under any evaluator's single-episode verdicts on these start states.
- `analysis/contact_sensitivity_planner_random_20seeds_local.json` and `analysis/timestep_convergence_planner_random_20seeds_local.json` (local CPU, MuJoCo 4.2.0; `benchmarks/contact_sensitivity.py --seeds 20`, `benchmarks/timestep_convergence.py --seeds 20`, dev start states 200000-200019; the time-step file was rerun on commit ff4fbc9 and is bit-identical): how much the reference physics depends on its contact settings and time step. Planner success 0.60 nominal; 0.30-0.50 with friction x0.5-x1.5, 0.20 and 0.10 with the contact time constant x0.5 and x2, 0.70 with an elliptic cone, unchanged with 10 or 50 solver iterations. Smaller time steps keep 70% of episode outcomes. Discussed in `docs/benchmark/scope.md`.
- `analysis/insert_success_threshold.json` (`benchmarks/insert_success_threshold.py`, local CPU, training seeds 1000-1039, horizon 200): the verdict threshold of the insertion task `ModoInsert-v0`, fixed before any benchmark run. Its success rule is insertion depth (stem at least 5 cm into the slot), and a fully inserted T ends below 0.95 coverage because the bar stops on the funnel. Over 200 episodes (insertion controller at noise 0, 0.25 and 0.5, the scripted planner, random) final coverage of at least 0.64 agrees with insertion at kappa 0.99, so `modo_sim.bench.metrics.TASK_SUCCESS_COVERAGE` uses 0.64 for this task. Success rates: controller 0.50, 0.35 and 0.18, planner 0.83, random 0.
- `push_t/fidelity_wm_big_mix20_s0_heldout_80seeds_p10_kaggle_run87a.json`: the mixed pool plus three held-out policies no world model was trained on (CEM planner at noise 0 and 0.5, chase rule), headline world model seed 0, Protocol 1.0, 80 start states (Kaggle run 87a). Spearman 0.984 over 13 policies, core 0.973 over 11; the held-out policies are ranked in their true order, but all three are weak (true coverage 0.19 to 0.30), so this tests only the low end of the pool.
- `push_t/fidelity_wm_big_random_s0_heldout_80seeds_p10_kaggle_run87b.json`: the held-out pool (mixed pool plus CEM planner at noise 0 and 0.5 and chase rule) with the large world model trained on random data only (seed 0), Protocol 1.0, 80 dev start states, Kaggle run 87b. Spearman 0.962, core 0.945, but verdict kappa 0.02 and false-fail rate 0.96; it scores the clean planner at 0.80 against 0.93 in physics, while the three held-out policies are imagined in their true order.
- `push_t/fidelity_wm_big_mix20_s2_mixed_80seeds_p10_test_kaggle_run88d.json`: the headline world model (large, 20% expert data, seed 2) on the mixed pool, Protocol 1.0, on the 80 **locked test start states** (900000 to 900079; the use is recorded in `TEST_SEED_LOG.md`), Kaggle run 88d. Spearman 0.927, core 0.857, verdict kappa 0.18 and false-fail rate 0.70 at coverage 0.95; on the dev start states the same model gives 0.988, 0.976, 0.19 and 0.73 (run 83d). The verdict gap holds on unseen start states; the ranking is a little lower.
- `push_t/fidelity_wm_big_mix20_s1_mixed_80seeds_p10_test_kaggle_run88c.json`: the same on the locked test start states for seed 1 (Kaggle run 88c, logged in `TEST_SEED_LOG.md`). Spearman 0.915, core 0.833, verdict kappa 0.24, false-fail rate 0.61; on the dev start states seed 1 gives 0.952, 0.905, 0.21 and 0.66 (run 79e).
- `push_t/fidelity_wm_big_mix20_s0_mixed_80seeds_p10_test_kaggle_run88b.json`: the same for seed 0 (Kaggle run 88b, logged). Spearman 0.915, core 0.833, verdict kappa 0.28, false-fail rate 0.64; on the dev start states seed 0 gives 0.964, 0.929, 0.27 and 0.67 (run 79d). Over the three seeds on the test start states: Spearman 0.92, 0.92, 0.93 and kappa 0.28, 0.24, 0.18.
- `push_t/offline_checkpoint_ranking_gpu_pool_heldout700000.json`: rollout-free ranking of the 10 Diffusion Policy checkpoints of the kit (`benchmarks/offline_checkpoint_ranking.py`, local CPU), on 50 held-out scripted-expert episodes (seeds 700000 to 700049, made with `training/generate_dataset.py --policy expert`; 7,963 windows) that no checkpoint was trained on. Each score is compared with the true final coverage in four GPU-track files, each against its own physics run. Denoising validation loss ranks the checkpoints at Spearman 0.09 to 0.13; the error of the first sampled action against the expert's at 0.81 to 0.83; the world models in the same files at 0.53 to 0.75 and the physics oracle at 0.65 (these 10 checkpoints differ little in quality). Within one family that imitates an available expert, action error picks checkpoints better than the world model; across policy families it does not (next entry).
- `push_t/offline_mixed_ranking_heldout700000.json`: the same rollout-free action error on the mixed-track pool (`benchmarks/offline_mixed_ranking.py`, local CPU, same 7,963 held-out windows, 2,000 sampled): the 5 kit Diffusion Policy checkpoints, the scripted planner at noise 0, 0.25 and 0.5 (replanning from each window's state), random and hold. Diffusion Policy errors are 0.66 to 1.12 cm, the noise-free planner's 1.82 cm, hold's 1.94 cm and random's 2.37 cm, so the planner that physics ranks best scores worse than every Diffusion Policy checkpoint and hold scores better than the noisy planners. Against the physics ranking of the mixed track (runs 79b, 79d, 79e, 83d), action error reaches Spearman 0.68 on all ten policies and 0.50 on the eight core ones (MMRV 0.125), while the large 20%-expert world models in the same files reach 0.95 to 0.99 (core 0.90 to 0.98). A rollout-free score that needs an expert's actions is no substitute for a world model when the pool mixes families.
- `push_t/action_sensitivity_{oracle,kit,big_random_s0,big_mix20_s0}_20seeds_kaggle_run89c.json`: how much each world model's predicted block pose responds to a changed action (`benchmarks/action_sensitivity.py`, #88; actions rotated by 90 degrees or set to zero for 5 steps at 670 moments from 20 dev start states, against the physics oracle at the same moments; Kaggle run 89c). Sensitivity (world-model effect over physics effect): oracle 1.00 (check); large 20%-expert model 1.00 to 1.01 (Diffusion Policy states 1.02 to 1.03, planner 0.99); large random-data model 1.03 to 1.05; kit model 1.04 to 1.05; on the random policy's states all three models under-react (0.81 to 0.92). Every model responds to actions about as much as physics on the states of the evaluated families, so the family bias of the random-data model is not explained by weak action response.
- `push_t/fqe_baseline_mixed_g{095,098}_5seeds_kaggle_run89a.json`: fitted Q evaluation as a rollout-free ranking baseline (`benchmarks/fqe_baseline.py`, #93; logged data 20 random + 20 expert episodes, 30 dev start states, 5 FQE seeds, against the physics oracle ranking; Kaggle run 89a). Spearman of the mean estimate 0.73 (gamma 0.95) and 0.60 (gamma 0.98); per FQE seed 0.09 to 0.66 and 0.18 to 0.83. FQE ranks policies less reliably and less stably than the world models, and is sensitive to its seed and discount.
- `analysis/verdict_diagnostics.json` (`benchmarks/verdict_diagnostics.py`): per Push-T result file, where false fails sit (imagined final coverage of episodes that pass in physics; share below 0.8 and at 0.9 or more), a 95% start-state bootstrap interval for kappa, and deployment regret next to the worst case the MMRV allows (Viola 2026).
- `analysis/core_metrics_all.json` (`scripts/recompute_core_metrics.py`): Spearman, Kendall tau-b, MMRV and pairwise agreement for every stored result file with per-policy scores (148 files), on all policies and on the core pool without the trivial anchors `random` and `hold` (both leave the block where it starts, so any model ranks them correctly for free). In the 139 files that contain anchors, dropping them lowers Spearman by a median of 0.047 (100 files by more than 0.02, at most 0.31, the small random-data posts model of run gha51815794909); for example run 75a goes from 0.976 to 0.952 and run 79d from 0.964 to 0.929. No rollouts; stored scores only.
- `analysis/verdict_threshold_sweep.json`: kappa when physics and model share one success threshold from 0.5 to 0.95, for the v0.2 oracles and models of runs 79a-e and two v0.1 models.
- `analysis/verdict_threshold_calibration.json` (`benchmarks/verdict_calibration.py`): physics keeps the task rule (final coverage at least 0.95); each world model gets its own pass threshold, fitted on its dev file (runs 79d, 79e, 83d; oracle 79b) by maximising kappa and applied unchanged to the same model on the 80 locked test start states (runs 88b-88d; oracle 89b). Fitted thresholds 0.93 to 0.94 (oracle 0.95). Test kappa moves only from 0.28, 0.24, 0.18 to 0.30, 0.26, 0.23, trading false fails (0.64, 0.61, 0.70 to 0.54, 0.37, 0.45) for false passes (0.08, 0.12, 0.11 to 0.11, 0.22, 0.21). The weak verdicts are per-episode scatter, not a calibration offset; the oracle, whose fitted threshold stays at 0.95, points to the velocity estimate as the cause.
- `push_t/velocity_channel_oracle_v02_experts_15seeds_local.json` (exploratory, local CPU): the physics oracle under v0.2 with three ways of giving the policy its velocities, on the same 45 planner episodes. Kappa 1.00 with simulator velocities, 0.72 with finite differences, 0.60 with the learned linear estimator. Finite differences mis-estimate the pusher's velocity by about 42% on average, because the position-controlled pusher changes speed within a control step.
- `push_t/velocity_channel_decomposition_oracle_v02_experts_15seeds_local.json` (exploratory, local CPU): the same planner episodes (protocol v0.2, noise 0, 0.25 and 0.5, 15 start states, 45 episodes per variant), with the pusher's and the block's velocities given to the policy separately. Kappa: finite differences for both 0.66; true pusher velocity with finite-difference block velocity 0.79; finite-difference pusher with true block velocity 0.57; pusher velocity from the known position controller (`--velocity controller`) with finite-difference block velocity 0.95 (false-fail 0.00); true velocities plus 0.01 m/s Gaussian noise 0.64. The pusher's velocity is what matters, and verdicts are sensitive to small errors in it. Spearman is 1.0 in every variant (three policies).
- `push_t/fidelity_wm_kit_dp4_planner_20seeds_p10_{diff,controller}_velocity_local.json` (exploratory, local CPU): the kit's reference world model, Protocol 1.0, 20 dev start states, four kit Diffusion Policy checkpoints (steps 10k, 30k, 50k, 100k) and the planner at noise 0, 0.25 and 0.5, with finite-difference and with controller pusher velocities. The controller velocity does not help this model: Spearman 0.857 to 0.786, kappa 0.06 to -0.01, false-fail 0.96 to 1.00. The model almost never imagines a success, so its verdicts are set by its own bias, not by the velocity channel. Kaggle run A tests the 20%-expert headline models.
- `push_t/fidelity_{oracle,wm_big_mix20_s0,wm_big_mix20_s1,wm_big_mix20_s2}_mixed_80seeds_p10_controller_velocity_kaggle_run91{d,a,b,c}.json`: the full-pool test of the controller velocity (Kaggle runs 91a-91d, commit fd74312, notebooks `research/notebooks/runs/kaggle_run91*_controller_velocity_cpu.ipynb`): physics oracle and the three headline world models, mixed pool, Protocol 1.0, 80 dev start states, `--velocity controller` (the pusher's velocity from the known position controller, the block's by finite difference). Against finite differences on the same physics episodes (runs 92a, 79d, 79e, 92b) the oracle's kappa rises from 0.41 to 0.49 and its false-fail rate falls from 0.59 to 0.49, but the world models do not gain: kappa 0.27 to 0.27, 0.21 to 0.16 and 0.20 to 0.11, false-fail rates 0.67 to 0.65, 0.66 to 0.71 and 0.73 to 0.79. Spearman stays 0.95 to 0.99 (core 0.93 to 0.98). The 45-episode planner pilot above (oracle kappa 0.95) does not carry over to the full pool, and the world models' verdict gap is not explained by the pusher-velocity estimate. Every paired 95% interval of the kappa change includes zero (oracle +0.08 [-0.02, 0.19]), so this is a descriptive result, not a demonstrated effect. Paired differences with intervals: `analysis/velocity_channel_comparison.json` (`benchmarks/velocity_channel_comparison.py`); every pair has identical physics episodes (0 differ).
- `push_t/fidelity_{oracle,wm_big_mix20_s2}_mixed_80seeds_p10_diff_velocity_paired_kaggle_run92{a,b}.json`: the finite-difference channel rerun on the cached physics of runs 91d and 91c (Kaggle runs 92a and 92b, commit fd74312, notebooks `research/notebooks/runs/kaggle_run92{a,b}_*_cpu.ipynb`), so the velocity comparison above is strictly paired: oracle Spearman 0.96 (core 0.93), kappa 0.41, false-fail 0.59; seed 2 Spearman 0.99 (core 0.98), kappa 0.20, false-fail 0.73. They agree with the earlier runs 79b (0.40) and 83d (0.19) within 0.01.
- Planned, not yet run: the velocity 2 x 2 on the physics oracle (issue #374). Runs 91 and 92 change only the pusher's velocity channel, so they cannot separate it from the block's. `--world-model oracle-velocity:{none,pusher,block,both}` gives the oracle's policies the simulator's velocity for that part and finite differences for the other; the notebook `research/notebooks/runs/kaggle_velocity_factorial_oracle_cpu.ipynb` runs the four cells on one ground-truth cache (same pool and 80 dev start states as run 92a, whose cache makes the `none` cell directly comparable), and `benchmarks/velocity_factorial.py` reports each factor's main effect and the interaction on kappa and the false-fail rate with paired 95% intervals. Learned world models have no true velocity of their own, so for them the pusher factor alone is measurable; that slice is `analysis/velocity_channel_comparison.json` above. No result file exists yet.
- `pick_place/fidelity_pp_{random,mix20,big_mix20}_s{1,2}_v1_80seeds_kaggle_run80{a,b}.json`: pick-and-place world models with training seeds 1 and 2 (Kaggle runs 80a, 80b), same protocol as run 76. Over seeds 0-2: random data Spearman 0.28-0.33, kappa about 0, false-fail 0.98-1.00; 20% expert data Spearman 0.96-1.00, kappa 0.59-0.62, false-fail 0.39-0.44; larger model kappa 0.65-0.68, false-fail 0.30-0.39.
- `pick_place/fidelity_pp_oracle_v1_80seeds_stages.json` and `analysis/pick_place_stage_check.json` (issue #58): failure-stage labels. A physics-oracle run with the stage confusion table (agreement 1.0 on 640 episodes), and the hand check of the state rule against MuJoCo contacts on 10 scripted-expert episodes (grasp within one step, place and release exact). See `pick_place/README.md`.
- `push_t/fidelity_wm_big_mix20_s0_mixed_80seeds_v02_learned_velocity_kaggle_run82b.json`: headline model under v0.2 with the learned velocity estimator instead of finite differences (Kaggle run 82b). Spearman 0.95, kappa 0.27, false-fail 0.62, false-pass 0.10: the same kappa as run 79d, so the estimator does not close the verdict gap.
- `push_t/fidelity_oracle_true_velocity_mixed_80seeds_matched_kaggle_run82a.json`: physics oracle with true velocities under protocol v0.1 (matched), mixed pool, 80 start states (Kaggle run 82a). Spearman 0.99 (core 0.98), kappa 0.41, false-fail 0.54, false-pass 0.07. With runs 79a to 79c it completes the 2x2: v0.1 + finite difference 0.35, v0.2 + finite difference 0.40, v0.1 + true velocity 0.41, v0.2 + true velocity 0.95, so both fixes are needed.
- `push_t/fidelity_oracle_learned_velocity_mixed_80seeds_v02_kaggle_run83c.json`: physics oracle under v0.2 with the learned velocity estimator (Kaggle run 83c). Kappa 0.41, the same as finite differences (0.40, run 79b): the estimator does not close the verdict gap on 80 start states either.
- `push_t/fidelity_wm_big_mix20_s2_mixed_80seeds_v02_kaggle_run83d.json`: headline architecture, training seed 2, under v0.2 (Kaggle run 83d). Spearman 0.99 (core 0.98), kappa 0.19, false-fail 0.73, false-pass 0.08, AUROC 0.78, deployment regret 0. With runs 79d and 79e: three seeds under v0.2, Spearman 0.952 to 0.988, kappa 0.19 to 0.27.
- `push_t/failure_boundary_wm_big_mix20_s0_mass_h300_v02_start60_kaggle_run85a.json`: the late-hand-over design over block mass with the headline world model (Kaggle run 85a). Order accuracy 0.5 over 2 pairs, gap error 0.5, every drop understated: at mass x15 the expert's true success falls to 0.15 while the world model predicts 0.75. 20 start states, preliminary.
- `push_t/failure_boundary_wm_big_mix20_s1_mass_h300_v02_start60_kaggle_run85e.json`: the same mass scan with the headline architecture's training seed 1 (Kaggle run 85e). Order accuracy 0.5 over 2 pairs, gap error 0.55, every drop understated, as for seed 0: at mass x15 the expert's true success is 0.15 while this model predicts 0.90. 20 start states, preliminary.
- `push_t/failure_boundary_wm_big_mix20_s0_friction_h300_v02_start60_seeds200020_kaggle_run86d.json`: the friction scan of run 85b on 20 new start states (200020 to 200039), same world model (Kaggle run 86d). Order accuracy 0.0 over 4 boundary pairs, gap error 0.83, every change understated: the clean planner's true success is 1.00 at nominal friction and 0 to 0.10 elsewhere, while the model predicts 0.70 to 0.85 at every value. Preliminary.
- `push_t/failure_boundary_wm_big_mix20_s1_friction_h300_v02_start60_kaggle_run86e.json`: the friction scan of run 85b with the second training seed of the headline world model, on the start states of run 85b (Kaggle run 86e). Order accuracy 0.2 over 5 boundary pairs, gap error 0.64, every change understated; at 4 and 12 times nominal friction the clean planner's true success is 0 while this model predicts 0.95. Preliminary.
- Superseded: `push_t/failure_boundary_wm_big_mix20_s0_mass_h300_v02_kaggle_run83a.json` and `push_t/failure_boundary_wm_big_mix20_s0_friction_h300_v02_kaggle_run83b.json` (Kaggle runs 83a, 83b) handed over to the world model on step 0, when the block had not moved, so its context frames were identical at every scan value (Diffusion Policy's imagined coverage was the same to 16 digits at every mass), and the scripted expert planned on the scanned scene. Kept for the record (registry status `superseded`); redone as runs 85a to 85e.
- `push_t/failure_boundary_oracle_friction_h300_v02_start60_kaggle_run85d.json` and `push_t/failure_boundary_wm_big_mix20_s0_friction_h300_v02_start60_kaggle_run85b.json`: failure boundary over block joint friction x0.25, 1, 4, 12 (20 start states, horizon 300, protocol v0.2, hand-over at step 60 so the context frames show the block moving, scripted expert planning on the nominal scene; Kaggle runs 85d and 85b). The physics oracle follows every success drop (order accuracy 1.0 over 5 pairs, gap error 0.04). The headline world model does not (order accuracy 0.2, gap error 0.67, every drop understated): for example the expert's true success is 0.95 at nominal friction and 0.00 at x0.25, x4 and x12, while the world model predicts 0.75 to 0.85 at all four. 20 start states, one model seed: preliminary until the 40-seed and second-seed runs.
- `push_t/failure_boundary_oracle_mass_h300_v02_start60_kaggle_run85c.json`: the same design over block mass x0.5, 2, 6, 15 with the physics oracle (Kaggle run 85c). Mass changes success less than friction: only 2 policy pairs differ by more than 0.3, and the oracle orders 1 of them correctly (gap error 0.25). Its largest miss is Diffusion Policy at mass x6 (true success 0.05, oracle 0.35), most likely the finite-difference velocity channel; 20 start states, preliminary.
- `analysis/verdict_breakdown.json` (`benchmarks/verdict_breakdown.py`): (1) episode verdicts of DINO-WM and JEPA-WM in their own Push-T (runs 69a/69b) at shared thresholds 0.3-0.6, next to the read-out ceiling (the same linear read-out on true states); at 0.5 they rank policies with Spearman 0.96 and 1.00 but reach kappa 0.42 and 0.33, with false-fail 0.62-0.70 against false-pass 0.03-0.04, close to their read-out ceilings of 0.34 and 0.39; (2) verdict agreement per policy family (planner, Diffusion Policy) for runs 79d/79e.
- `real/home_pusht_dynamics.json` (`scripts/real2sim/home/`): a second real setup without a robot, a red cardboard T pushed by hand with a flat stick and filmed from above with a phone (8 clips used, 127 one-second windows). On the 50 windows in which the block moved more than 1 cm, the block after 1 s is off by a median 2.42 cm (10.0 deg) if it is assumed not to move, 1.52 cm (5.9 deg) with Modo's default physics and 1.51 cm (10.2 deg) with physics fitted on other clips; distances assume an 18 cm bar (Modo's) and are 13.5%, 8.5% and 8.4% of the bar length.
- `real/home_pusht_round_dynamics.json` (`scripts/real2sim/home/`, main home check): the same kind of setup with a round rod (7.4 mm) and a measured box (bar 13.2 x 4 cm, stem 14 x 4 cm), 11 of 12 clips tracked with median IoU 0.95-0.97, 221 one-second windows, four folds with held-out clips. On the 117 windows in which the box moved more than 1 cm, the box after 1 s is off by a median 1.90 cm (18.7 deg) if assumed not to move, 1.59 cm (8.6 deg) with Modo's default physics and 1.26 cm (5.9 deg) with physics fitted on other clips.

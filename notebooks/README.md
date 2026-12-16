# Notebooks

## Start here

| Notebook |
| --- |
| [Quickstart on Colab: does a learned world model rank robot policies like physics?](colab_quickstart.ipynb) |
| [Push-L quickstart on Colab: the second task, two behaviour-cloning policies and a small Fidelity Benchmark](colab_quickstart_pushl.ipynb) |
| [Train the Diffusion Policy baseline on a free Colab GPU](colab_diffusion_policy.ipynb) |
| [Train the Diffusion Policy baseline on a free Kaggle GPU](kaggle_diffusion_policy.ipynb) |
| [Full research pipeline on a free Kaggle GPU: data, Diffusion Policy, world model, benchmark](kaggle_full_pipeline.ipynb) |

## Experiment runs

Every number in the README and on the website comes from one of these runs. Each notebook is the exact code that ran on a free Kaggle or Colab machine, and its outputs are in [`results/`](../results/).

| Run | Notebook | What it does |
| --- | --- | --- |
| 2 | [Diffusion decoder + Fidelity Benchmark v0.1 on a free Kaggle GPU](runs/kaggle_run2_decoder_fidelity.ipynb) | Uses the outputs of run 1 (kaggle_full_pipeline.ipynb): the GPU-trained Diffusion Policy checkpoints and World Model v0. |
| 3 | [A LeRobot Diffusion Policy on Modo Push-T (EnvHub)](runs/kaggle_run3_lerobot_diffusion.ipynb) | Trains LeRobot's image-based Diffusion Policy on clickpclick/modo-pusht-expert-lerobot-pixels, evaluates it on the EnvHub Space clickpclick/modo-pusht-env (50 episodes), and publishes the checkpoint a |
| 4 | [Fidelity Benchmark on a second policy family (scripted expert + noise)](runs/kaggle_run4_expert_family.ipynb) | So far every ranked policy was a Diffusion Policy checkpoint. |
| 5 | [GPU world model, two more training seeds (Fidelity v0.1 error bars)](runs/kaggle_run5_gpu_wm_seeds.ipynb) | The GPU-track result (Spearman 0.88, MMRV 0.018) comes from one training run. |
| 6 | [Fidelity Benchmark across two policy families at once](runs/kaggle_run6_mixed_families.ipynb) | Ranks one mixed pool on the same 50 seeds: the 10 Diffusion Policy checkpoints of clickpclick/modo-fidelity-kit, the scripted expert at 5 noise levels (eps = 0, 0.1, 0.25, 0.5, 0.75) and the random /  |
| 7 | [Does expert data fix the family-dependent bias?](runs/kaggle_run7_expert_data_family_bias.ipynb) | Runs 4 and 6 showed that the GPU world model (trained on random interaction only) under-rates the scripted expert far more than the Diffusion Policies. |
| 8 | [Family-dependent bias over three training seeds](runs/kaggle_run8_family_bias_seeds.ipynb) | Scores the random-data GPU world model, training seeds 0 (kit), 1 and 2 (run 5), on the fixed mixed pool of run 7: 5 Diffusion Policy checkpoints (10k to 90k), the scripted expert at eps 0 / 0.25 / 0. |
| 9 | [How much expert data does the world model need? (training only)](runs/kaggle_run9_expert_dose_training.ipynb) | Runs 7 and 8 showed that adding 20% scripted-expert episodes to the GPU world model's dynamics training raises Spearman on the mixed-family pool from 0.84 to 0.92 and halves the under-rating of the cl |
| 10 | [Expert-data dose response: Fidelity Benchmark (CPU)](runs/kaggle_run10_expert_dose_fidelity_cpu.ipynb) | Scores the four world models trained in run 9 (10% expert seed 0, 20% expert seed 2, 40% expert seeds 0 and 1) on the same 10-policy mixed pool as runs 7 and 8 (5 kit Diffusion Policy checkpoints, pla |
| 11 | [Expert-data dose response, more seeds (training only)](runs/kaggle_run11_expert_dose_more_seeds.ipynb) | Run 10 measured the dose response on the mixed-family pool: Spearman 0.84 (0% expert), 0.92 (10%, one seed), 0.92 (20%, three seeds), 0.98 (40%, two seeds). |
| 12 | [Capacity vs data, and a Push-L policy kit (GPU)](runs/kaggle_run12_capacity_and_pushl_policy.ipynb) | Two independent jobs, one per T4. |
| 13 | [More Push-L random interaction (CPU)](runs/kaggle_run13_pushl_random_data_cpu.ipynb) | The Push-L dataset has 400 random-interaction episodes; a GPU-scale Push-L world model (like the Push-T ones, 2,500 episodes) needs about 2,100 more. |
| 14 | [More Push-T expert demonstrations (CPU)](runs/kaggle_run14_pusht_expert_data_cpu.ipynb) | The Push-T expert set has 1,000 episodes, which caps the expert share of a 2,500-episode training set at 40%. |
| 15 | [Capacity x data: the large world model with expert data (GPU)](runs/kaggle_run15_capacity_with_expert_data.ipynb) | Run 12 trains the 4x larger dynamics network (--dyn-width 256) on random interaction only. |
| 16 | [Expert-data dose response, more seeds: Fidelity Benchmark (CPU)](runs/kaggle_run16_dose_more_seeds_fidelity_cpu.ipynb) | Scores the four world models trained in run 11 (10% expert seeds 1 and 2, 30% expert seed 0, 40% expert seed 2) on the same 10-policy mixed pool and protocol as runs 7, 8 and 10 (5 kit Diffusion Polic |
| 17 | [GPU-scale world models on Push-L (GPU)](runs/kaggle_run17_pushl_gpu_world_models.ipynb) | The small CPU world model broke on Push-L's mixed-family pool (Spearman 0.71, clean expert scored 0.34 against 0.95). |
| 18 | [Capacity x data: Fidelity Benchmark of the large world models (CPU)](runs/kaggle_run18_large_wm_fidelity_cpu.ipynb) | Scores the two large-dynamics world models from run 15 (--dyn-width 256; 20% and 40% expert data, seed 0) on the same 10-policy mixed pool and protocol as runs 7, 8, 10 and 16 (5 kit Diffusion Policy  |
| 19 | [Hallucination signals on GPU-scale world-model ensembles (CPU)](runs/kaggle_run19_hallucination_gpu_ensembles_cpu.ipynb) | On CPU-scale models, ensemble disagreement flagged steps where the world model is wrong (AUROC 0.77 on random data, 0.84 on unseen expert data), but not a wrong policy score or a shifted world. |
| 20 | [Expert-data dose response beyond 40%: 60% and 80% (GPU)](runs/kaggle_run20_expert_dose_60_80.ipynb) | The dose response so far (runs 7 to 11) stops at 40% expert data, because the Hugging Face expert set has 1,000 episodes. |
| 21 | [Push-L GPU track: Fidelity Benchmark (CPU)](runs/kaggle_run21_pushl_fidelity_cpu.ipynb) | On Push-L, the small CPU world model broke on a mixed-family pool (Spearman 0.71; clean expert scored 0.34 against 0.95). |
| 22 | [GPU-scale Push-L world models, second seed (GPU)](runs/kaggle_run22_pushl_gpu_world_models_seed1.ipynb) | Same as run 17 (Push-L, 2,500 episodes, autoencoder from scratch, 30k dynamics steps) with seed 1: random interaction only (GPU 0) and random plus 20% expert data (GPU 1). |
| 23 | [Expert-data dose 60% and 80%: Fidelity Benchmark (CPU)](runs/kaggle_run23_dose_60_80_fidelity_cpu.ipynb) | Scores the four world models trained in run 20 (60% expert seeds 0 and 1, 80% expert seeds 0 and 1) on the same 10-policy mixed pool and protocol as runs 7, 8, 10 and 16 (5 kit Diffusion Policy checkp |
| 24 | [Expert-data dose response, third seeds: 60%, 80% and two more 30% seeds (GPU)](runs/kaggle_run24_dose_third_seeds_gpu.ipynb) | Runs 9, 11 and 20 give the 10%, 20% and 40% points three training seeds each, but 60% and 80% only two and 30% only one. |
| 25 | [Push-T with posts: datasets (CPU)](runs/kaggle_run25_posts_data_cpu.ipynb) | First datasets for the third task, ModoPushTPosts-v0 (Push-T with four fixed posts): 2,500 random-interaction episodes (seeds 0–2499) for world models and 600 scripted-expert episodes (seeds 0–599) fo |
| 26 | [Push-T with posts: GPU-scale world models (GPU)](runs/kaggle_run26_posts_gpu_world_models.ipynb) | GPU-scale world models for ModoPushTPosts-v0 with the Push-L recipe of run 17, 2,500 episodes each: random interaction only (GPU 0) and random plus 20% scripted-expert episodes (GPU 1), seed 0. |
| 26 | [Run 26 (Colab) — Push-T with posts: world models on a free T4](runs/colab_run26_posts_world_models.ipynb) | The Colab version of Kaggle run 26: two world models for ModoPushTPosts-v0 with the Push-L recipe (2,500 episodes, autoencoder 20k steps, dynamics 30k steps, seed 0), one after the other on one GPU: r |
| 26b | [Push-T with posts: GPU-scale world models (GPU), each uploaded to Hugging Face when done](runs/kaggle_run26b_posts_gpu_world_models_upload.ipynb) | GPU-scale world models for ModoPushTPosts-v0 with the Push-L recipe of run 17, 2,500 episodes each: random interaction only (GPU 0) and random plus 20% scripted-expert episodes (GPU 1), seed 0. |
| 27 | [Push-T with posts: Diffusion Policy kit (GPU)](runs/kaggle_run27_posts_policy_and_seed1_gpu.ipynb) | A state-based Diffusion Policy on ModoPushTPosts-v0 trained on the run 25 expert demonstrations, 100k steps with a checkpoint every 20k steps: the policy pool for the posts Fidelity Benchmark (run 28) |
| 28 | [Push-T with posts: Fidelity Benchmark (CPU)](runs/kaggle_run28_posts_fidelity_cpu.ipynb) | Scores the physics oracle and the posts world models (runs 26 and 27) on a 10-policy mixed pool: the five posts Diffusion Policy checkpoints of run 27 (20k–100k steps), the scripted expert at eps 0 /  |
| 29 | [Expert-data dose, third seeds: Fidelity Benchmark (CPU)](runs/kaggle_run29_dose_third_seeds_fidelity_cpu.ipynb) | Scores the four world models trained in run 24 (60% expert seed 2, 80% expert seed 2, 30% expert seeds 1 and 2) on the same 10-policy mixed pool and protocol as runs 7, 8, 10, 16 and 23 (5 kit Diffusi |
| 30 | [Large world models without expert data: Fidelity Benchmark (CPU)](runs/kaggle_run30_large_random_wm_fidelity_cpu.ipynb) | Scores the two large-dynamics world models from run 12 (--dyn-width 256, random interaction only, seeds 0 and 1) on the same 10-policy mixed pool and protocol as runs 7, 8, 10, 16 and 18 (5 kit Diffus |
| 31 | [GPU-scale Push-L world models, third seed (GPU)](runs/kaggle_run31_pushl_gpu_world_models_seed2.ipynb) | Same as runs 17 and 22 (Push-L, 2,500 episodes, autoencoder from scratch, 30k dynamics steps) with seed 2: random interaction only (GPU 0) and random plus 20% expert data (GPU 1). |
| 32 | [The large world model with 20% expert data, seeds 1 and 2 (GPU)](runs/kaggle_run32_large_wm_mix20_seeds12_gpu.ipynb) | Run 15 trained the 4x larger dynamics network (--dyn-width 256) with 20% expert data for one seed, and its Fidelity score (run 18: Spearman 0.96, MMRV 0.004) is the best of any learned model on the mi |
| 33 | [Push-L GPU track, seed 1 world models: Fidelity Benchmark (CPU)](runs/kaggle_run33_pushl_fidelity_seed1_cpu.ipynb) | Run 21 scored the seed-0 GPU-scale Push-L world models (random data: Spearman 0.96; random plus 20% expert data: 0.98). |
| 34 | [Push-L GPU track, seed 2 world models: Fidelity Benchmark (CPU)](runs/kaggle_run34_pushl_fidelity_seed2_cpu.ipynb) | Run 21 scored the seed-0 GPU-scale Push-L world models (random data: Spearman 0.96; random plus 20% expert data: 0.98). |
| 35 | [Large world model, 20% expert data, seeds 1 and 2: Fidelity Benchmark (CPU)](runs/kaggle_run35_large_wm_mix20_seeds12_fidelity_cpu.ipynb) | Run 18 scored the large-dynamics world model (--dyn-width 256, 20% expert data, seed 0) at Spearman 0.96 and MMRV 0.004 on the 10-policy mixed pool, the best of any learned model, but with one seed. |
| 36 | [Phase 2 gate: a policy trained inside the world model (GPU)](runs/kaggle_run36_phase2_policy_in_world_model_gpu.ipynb) | Phase 2 asks whether a policy trained inside the world model works in MuJoCo. |
| 37 | [Publish the Push-T-with-posts datasets to Hugging Face (CPU)](runs/kaggle_run37_publish_posts_data_cpu.ipynb) | Unpacks the run 25 episodes (600 expert, 2,500 random) and uploads them to the dataset clickpclick/modo-pusht-posts, so other machines (Colab) can train on them. |
| 38 | [Publish the posts world models of training seed 1 to Hugging Face (CPU)](runs/kaggle_run38_publish_posts_world_models_s1_cpu.ipynb) | Uploads wm_posts_random_s1 and wm_posts_mix20_s1 from Kaggle run 27 to clickpclick/modo-posts-world-models (folders posts_random_s1, posts_mix20_s1), with each model's training log. |
| 39 | [Large world model, 40% expert data, seeds 1 and 2 (GPU)](runs/kaggle_run39_large_wm_mix40_seeds12_gpu.ipynb) | Repeats run 15's large-dynamics model with 40% expert data for seeds 1 and 2, one per T4. |
| 40 | [Large world model, 40% expert data, seeds 1 and 2: Fidelity Benchmark (CPU)](runs/kaggle_run40_large_wm_mix40_seeds12_fidelity_cpu.ipynb) | Scores the run 39 models on the mixed-family track (30 seeds). |
| 41 | [How many start states? Physics oracle on the mixed-family track, 80 seeds (CPU)](runs/kaggle_run41_seed_count_oracle_cpu.ipynb) | Per-start-state coverage for the oracle on the 10-policy mixed pool, for the seed-count study and 95% intervals. Result: oracle 0.96 [0.88, 1.00] at 80 seeds ([results](../results/fidelity_seed_count_kaggle_run41_42.json)). |
| 42 | [How many start states? The kit world model on the mixed-family track, 80 seeds (CPU)](runs/kaggle_run42_seed_count_kit_wm_cpu.ipynb) | The same for the GPU World Model v0 of the Fidelity kit. Result: 0.92 [0.72, 0.96] at 80 seeds; 30 seeds give a stable true ranking (0.98 agreement with 80) ([results](../results/fidelity_seed_count_kaggle_run41_42.json)). |
| 43 | [Posts track with confidence intervals (CPU)](runs/kaggle_run43_posts_fidelity_ci_cpu.ipynb) | Repeats the oracle and the two 20%-expert posts world models of run 28 with per-start-state values. Result: oracle 0.93 [0.64, 0.96], world models 0.81 [0.60, 0.93] and 0.70 [0.41, 0.92] ([results](../results/fidelity_posts_ci_kaggle_run43.json)). |
| 44 | [Dynamics shift on GPU-scale ensembles (CPU)](runs/kaggle_run44_dynamics_shift_gpu_ensembles_cpu.ipynb) | Does ensemble disagreement notice a slippery, sticky or heavy world with GPU-scale models (10% and 40% expert data)? Result: no, shift-detection AUROC 0.51–0.56 ([results](../results/dynamics_shift_gpu_kaggle_run44.json)). |
| 45 | [Large world model, 80% expert data, seeds 0 and 1 (GPU)](runs/kaggle_run45_large_wm_mix80_seeds01_gpu.ipynb) | The large-dynamics model (--dyn-width 256) with 500 random + 2,000 expert episodes, one seed per T4; inputs run 1 and run 14. |
| 46 | [Large world model, 80% expert data, seeds 0 and 1: Fidelity Benchmark (CPU)](runs/kaggle_run46_large_wm_mix80_seeds01_fidelity_cpu.ipynb) | Scores the run 45 models on the mixed-family track (30 seeds, bootstrap 95% intervals). |
| 47 | [Behaviour cloning as a third policy family (CPU)](runs/kaggle_run47_bc_policy_family_cpu.ipynb) | Trains BC policies for 5, 15, 50 and 150 epochs and adds them to the mixed pool (14 policies); scores it with the oracle and the kit world model (30 seeds). Result: Spearman 0.98 (oracle) and 0.96 (kit WM); both under-rate the stronger BC policies, the oracle because BC reacts to estimated velocities ([results](../results/fidelity_bc_family_kaggle_run47.json)). |
| 48 | [Posts track with 80 start states: physics oracle (CPU)](runs/kaggle_run48_posts_80seeds_oracle_cpu.ipynb) | The posts mixed-family track with 80 start states, so the oracle vs world-model gap gets narrower intervals than in runs 28 and 43. |
| 49 | [Posts track with 80 start states: 20%-expert world model, seed 0 (CPU)](runs/kaggle_run49_posts_mix20_s0_80seeds_cpu.ipynb) | The same for posts_mix20_s0. |
| 50 | [Posts track with 80 start states: 20%-expert world model, seed 1 (CPU)](runs/kaggle_run50_posts_mix20_s1_80seeds_cpu.ipynb) | The same for posts_mix20_s1. |
| 51 | [Push-T GPU track with 80 start states: physics oracle (CPU)](runs/kaggle_run51_gpu_track_80seeds_oracle_cpu.ipynb) | How firm is the oracle ceiling (Spearman 0.80 with 50 start states) on the 10 close Diffusion Policy checkpoints? Result: 0.94 [0.78, 0.98] with 80 start states ([results](../results/fidelity_gpu_track_oracle_80seeds_kaggle_run51.json)). |
| 52 | [Push-T GPU track with 80 start states: kit world model (CPU)](runs/kaggle_run52_gpu_track_80seeds_kit_wm_cpu.ipynb) | The same for the kit's GPU World Model v0. |
| 53 | [Behaviour-cloning family scored by a 40%-expert world model (CPU)](runs/kaggle_run53_bc_family_wm_mix40_cpu.ipynb) | Does expert data fix the world model's bias against BC policies, as it does for the scripted planner? Same pool and BC checkpoints as run 47. |

## Publishing

Notebooks that upload datasets and models to Hugging Face.

| Notebook |
| --- |
| [Publish the LeRobot EnvHub Space](publish/kaggle_publish_envhub.ipynb) |
| [Publish the Fidelity Kit to Hugging Face](publish/kaggle_publish_fidelity_kit.ipynb) |
| [Publish the LeRobot datasets to Hugging Face](publish/kaggle_publish_lerobot.ipynb) |
| [Publish updates to Hugging Face (Space README, policy kit README, Push-L datasets)](publish/kaggle_publish_updates.ipynb) |

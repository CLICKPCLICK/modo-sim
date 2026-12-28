# Notebooks and runs

## Rerun a result file with one command

Every benchmark result file records the command that wrote it, the modo-sim version and commit, the MuJoCo and
PyTorch versions and, for a checkpoint, the world model's SHA-256. `modo-eval reproduce` reads those, reruns the
same command and compares the new run with the file, start state by start state:

```bash
modo-eval reproduce result.json              # the full recorded run
modo-eval reproduce result.json --seeds 3    # only the first 3 start states, much quicker
modo-eval reproduce result.json --dry-run    # print the checks and the command, run nothing
```

What it does:

1. **Checks versions.** Each recorded version or hash that differs on your machine is printed (for example
   "MuJoCo: the result used 4.2.0, this machine has 3.3.0"). A different MuJoCo build or PyTorch version can
   change the last digits, enough to flip a contact-rich episode; `pip install "modo-sim[bench]"` pins the
   benchmark's MuJoCo build.
2. **Rebuilds the command.** The recorded `modo-eval` or `fidelity.py` command is run again with a new output
   file and a new, empty physics cache, so physics is really rerun and not read back from a cache. Bootstrap
   intervals and the API check are skipped, because they change no per-start-state value. A policy or world-model
   path from a Hugging Face cache on another machine (`.../models--OWNER--REPO/snapshots/REVISION/FILE`) is
   downloaded again at that exact revision.
3. **Compares.** For every policy, the physics and imagined final coverage of each start state are compared with
   the file. Each policy is reported as identical or different, with the start states that differ.

The exit code is 0 when everything matches (within `--tol`, default 1e-9), 1 when some values differ and 2 when
the file cannot be rerun (not a pushing-task result, no recorded command, a missing world model or policy).
`--out rerun.json` keeps the new result file.

Results on the locked test start states (`--split test`, from 900000) are rerun only with
`--log-test-use "<reason>"`; the reason is added to the test-seed log like any other use of the test set.
`modo-eval verify result.json` is the quicker check that needs no rerun: it recomputes a file's summary from the
per-start-state values it already holds.

## Start here

| Notebook |
| --- |
| [Quickstart on Colab: does a learned world model rank robot policies like physics?](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/colab_quickstart.ipynb) |
| [Train the Diffusion Policy baseline on a free Colab GPU](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/colab_diffusion_policy.ipynb) |
| [Train the Diffusion Policy baseline on a free Kaggle GPU](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/kaggle_diffusion_policy.ipynb) |
| [Full research pipeline on a free Kaggle GPU: data, Diffusion Policy, world model, benchmark](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/kaggle_full_pipeline.ipynb) |

## Experiment runs

Every number in the README and on the website comes from one of these runs. Each notebook is the exact code that ran on a free Kaggle or Colab machine, and its outputs are in [`research/results/`](https://github.com/CLICKPCLICK/modo-sim/tree/main/research/results).

| Run | Notebook | What it does |
| --- | --- | --- |
| 2 | [Diffusion decoder + Fidelity Benchmark v0.1 on a free Kaggle GPU](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run2_decoder_fidelity.ipynb) | Uses the outputs of run 1 (kaggle_full_pipeline.ipynb): the GPU-trained Diffusion Policy checkpoints and World Model v0. |
| 3 | [A LeRobot Diffusion Policy on Modo Push-T (EnvHub)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run3_lerobot_diffusion.ipynb) | Trains LeRobot's image-based Diffusion Policy on clickpclick/modo-pusht-expert-lerobot-pixels, evaluates it on the EnvHub Space clickpclick/modo-pusht-env (50 episodes), and publishes the checkpoint a |
| 4 | [Fidelity Benchmark on a second policy family (scripted expert + noise)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run4_expert_family.ipynb) | So far every ranked policy was a Diffusion Policy checkpoint. |
| 5 | [GPU world model, two more training seeds (Fidelity v0.1 error bars)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run5_gpu_wm_seeds.ipynb) | The GPU-track result (Spearman 0.88, MMRV 0.018) comes from one training run. |
| 6 | [Fidelity Benchmark across two policy families at once](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run6_mixed_families.ipynb) | Ranks one mixed pool on the same 50 seeds: the 10 Diffusion Policy checkpoints of clickpclick/modo-fidelity-kit, the scripted expert at 5 noise levels (eps = 0, 0.1, 0.25, 0.5, 0.75) and the random /  |
| 7 | [Does expert data fix the family-dependent bias?](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run7_expert_data_family_bias.ipynb) | Runs 4 and 6 showed that the GPU world model (trained on random interaction only) under-rates the scripted expert far more than the Diffusion Policies. |
| 8 | [Family-dependent bias over three training seeds](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run8_family_bias_seeds.ipynb) | Scores the random-data GPU world model, training seeds 0 (kit), 1 and 2 (run 5), on the fixed mixed pool of run 7: 5 Diffusion Policy checkpoints (10k to 90k), the scripted expert at eps 0 / 0.25 / 0. |
| 9 | [How much expert data does the world model need? (training only)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run9_expert_dose_training.ipynb) | Runs 7 and 8 showed that adding 20% scripted-expert episodes to the GPU world model's dynamics training raises Spearman on the mixed-family pool from 0.84 to 0.92 and halves the under-rating of the cl |
| 10 | [Expert-data dose response: Fidelity Benchmark (CPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run10_expert_dose_fidelity_cpu.ipynb) | Scores the four world models trained in run 9 (10% expert seed 0, 20% expert seed 2, 40% expert seeds 0 and 1) on the same 10-policy mixed pool as runs 7 and 8 (5 kit Diffusion Policy checkpoints, pla |
| 11 | [Expert-data dose response, more seeds (training only)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run11_expert_dose_more_seeds.ipynb) | Run 10 measured the dose response on the mixed-family pool: Spearman 0.84 (0% expert), 0.92 (10%, one seed), 0.92 (20%, three seeds), 0.98 (40%, two seeds). |
| 12 | [Capacity vs data, and a Push-L policy kit (GPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run12_capacity_and_pushl_policy.ipynb) | Two independent jobs, one per T4. |
| 13 | [More Push-L random interaction (CPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run13_pushl_random_data_cpu.ipynb) | The Push-L dataset has 400 random-interaction episodes; a GPU-scale Push-L world model (like the Push-T ones, 2,500 episodes) needs about 2,100 more. |
| 14 | [More Push-T expert demonstrations (CPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run14_pusht_expert_data_cpu.ipynb) | The Push-T expert set has 1,000 episodes, which caps the expert share of a 2,500-episode training set at 40%. |
| 15 | [Capacity x data: the large world model with expert data (GPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run15_capacity_with_expert_data.ipynb) | Run 12 trains the 4x larger dynamics network (--dyn-width 256) on random interaction only. |
| 16 | [Expert-data dose response, more seeds: Fidelity Benchmark (CPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run16_dose_more_seeds_fidelity_cpu.ipynb) | Scores the four world models trained in run 11 (10% expert seeds 1 and 2, 30% expert seed 0, 40% expert seed 2) on the same 10-policy mixed pool and protocol as runs 7, 8 and 10 (5 kit Diffusion Polic |
| 17 | [GPU-scale world models on Push-L (GPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run17_pushl_gpu_world_models.ipynb) | The small CPU world model broke on Push-L's mixed-family pool (Spearman 0.71, clean expert scored 0.34 against 0.95). |
| 18 | [Capacity x data: Fidelity Benchmark of the large world models (CPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run18_large_wm_fidelity_cpu.ipynb) | Scores the two large-dynamics world models from run 15 (--dyn-width 256; 20% and 40% expert data, seed 0) on the same 10-policy mixed pool and protocol as runs 7, 8, 10 and 16 (5 kit Diffusion Policy  |
| 19 | [Hallucination signals on GPU-scale world-model ensembles (CPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run19_hallucination_gpu_ensembles_cpu.ipynb) | On CPU-scale models, ensemble disagreement flagged steps where the world model is wrong (AUROC 0.77 on random data, 0.84 on unseen expert data), but not a wrong policy score or a shifted world. |
| 20 | [Expert-data dose response beyond 40%: 60% and 80% (GPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run20_expert_dose_60_80.ipynb) | The dose response so far (runs 7 to 11) stops at 40% expert data, because the Hugging Face expert set has 1,000 episodes. |
| 21 | [Push-L GPU track: Fidelity Benchmark (CPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run21_pushl_fidelity_cpu.ipynb) | On Push-L, the small CPU world model broke on a mixed-family pool (Spearman 0.71; clean expert scored 0.34 against 0.95). |
| 22 | [GPU-scale Push-L world models, second seed (GPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run22_pushl_gpu_world_models_seed1.ipynb) | Same as run 17 (Push-L, 2,500 episodes, autoencoder from scratch, 30k dynamics steps) with seed 1: random interaction only (GPU 0) and random plus 20% expert data (GPU 1). |
| 23 | [Expert-data dose 60% and 80%: Fidelity Benchmark (CPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run23_dose_60_80_fidelity_cpu.ipynb) | Scores the four world models trained in run 20 (60% expert seeds 0 and 1, 80% expert seeds 0 and 1) on the same 10-policy mixed pool and protocol as runs 7, 8, 10 and 16 (5 kit Diffusion Policy checkp |
| 24 | [Expert-data dose response, third seeds: 60%, 80% and two more 30% seeds (GPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run24_dose_third_seeds_gpu.ipynb) | Runs 9, 11 and 20 give the 10%, 20% and 40% points three training seeds each, but 60% and 80% only two and 30% only one. |
| 25 | [Push-T with posts: datasets (CPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run25_posts_data_cpu.ipynb) | First datasets for the third task, ModoPushTPosts-v0 (Push-T with four fixed posts): 2,500 random-interaction episodes (seeds 0–2499) for world models and 600 scripted-expert episodes (seeds 0–599) for a Diffusion Policy and for the expert share of the data mix. |
| 26 | [Push-T with posts: GPU-scale world models (GPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run26_posts_gpu_world_models.ipynb) | GPU-scale world models for ModoPushTPosts-v0 with the Push-L recipe of run 17, 2,500 episodes each: random interaction only (GPU 0) and random plus 20% scripted-expert episodes (GPU 1), seed 0. |
| 26 | [Run 26 (Colab) — Push-T with posts: world models on a free T4](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/colab_run26_posts_world_models.ipynb) | The Colab version of Kaggle run 26: two world models for ModoPushTPosts-v0 with the Push-L recipe (2,500 episodes, autoencoder 20k steps, dynamics 30k steps, seed 0), one after the other on one GPU: r |
| 26b | [Push-T with posts: GPU-scale world models (GPU), each uploaded to Hugging Face when done](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run26b_posts_gpu_world_models_upload.ipynb) | GPU-scale world models for ModoPushTPosts-v0 with the Push-L recipe of run 17, 2,500 episodes each: random interaction only (GPU 0) and random plus 20% scripted-expert episodes (GPU 1), seed 0. |
| 27 | [Push-T with posts: Diffusion Policy kit (GPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run27_posts_policy_and_seed1_gpu.ipynb) | A state-based Diffusion Policy on ModoPushTPosts-v0 trained on the run 25 expert demonstrations, 100k steps with a checkpoint every 20k steps: the policy pool for the posts Fidelity Benchmark (run 28) |
| 28 | [Push-T with posts: Fidelity Benchmark (CPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run28_posts_fidelity_cpu.ipynb) | Scores the physics oracle and the posts world models (runs 26 and 27) on a 10-policy mixed pool: the five posts Diffusion Policy checkpoints of run 27 (20k–100k steps), the scripted expert at eps 0 /  |
| 29 | [Expert-data dose, third seeds: Fidelity Benchmark (CPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run29_dose_third_seeds_fidelity_cpu.ipynb) | Scores the four world models trained in run 24 (60% expert seed 2, 80% expert seed 2, 30% expert seeds 1 and 2) on the same 10-policy mixed pool and protocol as runs 7, 8, 10, 16 and 23 (5 kit Diffusi |
| 30 | [Large world models without expert data: Fidelity Benchmark (CPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run30_large_random_wm_fidelity_cpu.ipynb) | Scores the two large-dynamics world models from run 12 (--dyn-width 256, random interaction only, seeds 0 and 1) on the same 10-policy mixed pool and protocol as runs 7, 8, 10, 16 and 18 (5 kit Diffus |
| 31 | [GPU-scale Push-L world models, third seed (GPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run31_pushl_gpu_world_models_seed2.ipynb) | Same as runs 17 and 22 (Push-L, 2,500 episodes, autoencoder from scratch, 30k dynamics steps) with seed 2: random interaction only (GPU 0) and random plus 20% expert data (GPU 1). |
| 32 | [The large world model with 20% expert data, seeds 1 and 2 (GPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run32_large_wm_mix20_seeds12_gpu.ipynb) | Run 15 trained the 4x larger dynamics network (--dyn-width 256) with 20% expert data for one seed, and its Fidelity score (run 18: Spearman 0.96, MMRV 0.004) is the best of any learned model on the mi |
| 33 | [Push-L GPU track, seed 1 world models: Fidelity Benchmark (CPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run33_pushl_fidelity_seed1_cpu.ipynb) | Run 21 scored the seed-0 GPU-scale Push-L world models (random data: Spearman 0.96; random plus 20% expert data: 0.98). |
| 34 | [Push-L GPU track, seed 2 world models: Fidelity Benchmark (CPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run34_pushl_fidelity_seed2_cpu.ipynb) | Run 21 scored the seed-0 GPU-scale Push-L world models (random data: Spearman 0.96; random plus 20% expert data: 0.98). |
| 35 | [Large world model, 20% expert data, seeds 1 and 2: Fidelity Benchmark (CPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run35_large_wm_mix20_seeds12_fidelity_cpu.ipynb) | Run 18 scored the large-dynamics world model (--dyn-width 256, 20% expert data, seed 0) at Spearman 0.96 and MMRV 0.004 on the 10-policy mixed pool, the best of any learned model, but with one seed. |
| 36 | [Phase 2 gate: a policy trained inside the world model (GPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run36_phase2_policy_in_world_model_gpu.ipynb) | Phase 2 asks whether a policy trained inside the world model works in MuJoCo. |
| 37 | [Publish the Push-T-with-posts datasets to Hugging Face (CPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run37_publish_posts_data_cpu.ipynb) | Unpacks the run 25 episodes (600 expert, 2,500 random) and uploads them to the dataset clickpclick/modo-pusht-posts, so other machines (Colab) can train on them. |
| 38 | [Publish the posts world models of training seed 1 to Hugging Face (CPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run38_publish_posts_world_models_s1_cpu.ipynb) | Uploads wm_posts_random_s1 and wm_posts_mix20_s1 from Kaggle run 27 to clickpclick/modo-posts-world-models (folders posts_random_s1, posts_mix20_s1), with each model's training log. |
| 39 | [Large world model, 40% expert data, seeds 1 and 2 (GPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run39_large_wm_mix40_seeds12_gpu.ipynb) | Repeats run 15's large-dynamics model with 40% expert data for seeds 1 and 2, one per T4. |
| 40 | [Large world model, 40% expert data, seeds 1 and 2: Fidelity Benchmark (CPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run40_large_wm_mix40_seeds12_fidelity_cpu.ipynb) | Scores the run 39 models on the mixed-family track (30 seeds). |
| 41 | [How many start states? Physics oracle on the mixed-family track, 80 seeds (CPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run41_seed_count_oracle_cpu.ipynb) | Per-start-state coverage for the oracle on the 10-policy mixed pool, for the seed-count study and 95% intervals. |
| 42 | [How many start states? The kit world model on the mixed-family track, 80 seeds (CPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run42_seed_count_kit_wm_cpu.ipynb) | The same for the GPU World Model v0 of the Fidelity kit. |
| 43 | [Posts track with confidence intervals (CPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run43_posts_fidelity_ci_cpu.ipynb) | Repeats the oracle and the two 20%-expert posts world models of run 28 with per-start-state values. |
| 44 | [Dynamics shift on GPU-scale ensembles (CPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run44_dynamics_shift_gpu_ensembles_cpu.ipynb) | Does ensemble disagreement notice a slippery, sticky or heavy world with GPU-scale models (10% and 40% expert data)? |
| 45 | [Large world model, 80% expert data, seeds 0 and 1 (GPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run45_large_wm_mix80_seeds01_gpu.ipynb) | The large-dynamics model (--dyn-width 256) with 500 random + 2,000 expert episodes, one seed per T4; inputs run 1 and run 14. |
| 46 | [Large world model, 80% expert data, seeds 0 and 1: Fidelity Benchmark (CPU)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/runs/kaggle_run46_large_wm_mix80_seeds01_fidelity_cpu.ipynb) | Scores the run 45 models on the mixed-family track (30 seeds, bootstrap 95% intervals). |

## Seeding

Every random number in modo-sim comes from a generator built from an explicit seed, so a rerun with the same
arguments on the same machine gives the same files bit for bit. `modo_sim.seeding` is the one place for this:

| Source | Where the seed comes from |
| --- | --- |
| Environments (start states, domain randomisation, occluders, camera shifts) | `env.reset(seed=...)`; MuJoCo itself draws no random numbers |
| Benchmark episodes | start state `first_seed + i` (`--first-seed`, `--split`); scripted policies get their own generator per start state |
| NumPy | `modo_sim.seeding.numpy_rng(seed, *stream)`, the same stream as `np.random.default_rng(seed)` (or `default_rng([seed, *stream])`) |
| PyTorch | `torch_generator(seed, *stream)` passed as `generator=`, or `seed_everything(seed)` once at the start of a training script (the same stream as `torch.manual_seed(seed)`) |
| Python's `random` | not used by modo-sim; `seed_everything` seeds it for other libraries |

```python
from modo_sim.seeding import numpy_rng, seed_everything, stream_seed

seed_everything(0)                 # random, NumPy's legacy generator and PyTorch, for third-party code
rng = numpy_rng(0)                 # what modo-sim code uses
noise_rng = numpy_rng(0, 1)        # an independent sub-stream of seed 0
child = stream_seed(0, 1)          # the same idea as an integer, e.g. for a worker process
```

Global random state is not allowed in `modo_sim/`, `training/`, `benchmarks/` or `scripts/`: no
`np.random.seed`, no legacy calls such as `np.random.rand` or `np.random.choice`, no `default_rng()` without a
seed, no `random.random()`, and inside `modo_sim/` no `torch.randn` without `generator=`. `tests/test_seeding.py`
scans the source tree for these and lists the few deliberate exceptions with their reason. It also reruns, on
CPU, dataset generation (`training/generate_dataset.py`, one worker against two), a Fidelity run with the oracle
world model (`python -m modo_sim.bench.fidelity`, one worker against two), a short world-model training
(`training/train_world_model.py`) and an environment rollout, each with a different `PYTHONHASHSEED`, and checks
that the outputs match bit for bit (apart from the recorded command line and wall time).

What a seed does not fix: results on a GPU, on another CPU type, or with another MuJoCo, NumPy or PyTorch build
can differ in the last bits, which is why result files record their environment and the benchmark pins MuJoCo.
Use `modo-eval reproduce RESULT.json` to compare a rerun with a stored result start state by start state.

## Stopping and resuming long runs

A run that stops (a Kaggle session limit, a closed laptop) continues where it stopped: see
[Long runs: stop and resume](long-runs.md).

## Estimate the run time first

```bash
modo-eval --world-model my_wm:MyWorldModel --track mixed --estimate                  # print the estimate, run nothing
modo-eval --world-model my_wm:MyWorldModel --track mixed --time-limit 60             # warn if over 60 min, then run
python -m modo_sim.bench.fidelity --world-model wm.pt ... --estimate --max-minutes 90  # the same for the script
```

`--estimate` times a short pilot of every policy on the real code path (one start state at 5 and at 15 steps, in
physics and in the world model), fits each policy's fixed cost (loading, environment setup) and cost per step, and
scales them to the run's start states, horizon and `--workers` (policies go to the next free worker, as in the
run). It prints the total and the slowest policies, writes nothing and exits; the exit code is 3 when the
estimate is over `--time-limit` (for `modo_sim.bench.fidelity` the limit defaults to `--max-minutes`, since a run
that reaches it stops and has to be resumed). Without `--estimate`, `--time-limit` runs the pilot first, prints a
warning when the estimate is over, and goes on with the run. `modo-eval` runs the pilot after the kit download
and the API check, so the Diffusion Policy checkpoints are timed too; `--dry-run` remains the way to see a track
without downloading anything.

The estimate is for this machine and is accurate to roughly a factor of 1.5: it leaves out the bootstrap, a
ground-truth cache shared across runs, and policies whose cost per step changes over an episode.

## Shared physics cache for long runs

Physics rollouts do not depend on the world model, so every scoring run of a track computes the same ones; on
Kaggle that is most of a run's CPU time. `scripts/gt_cache_sync.py` fetches a cache that was already filled and
checks it before use:

```python
# first cell of a Kaggle or Colab notebook, after installing modo-sim
!python scripts/gt_cache_sync.py download --repo clickpclick/modo-gt-cache --out /kaggle/working/gt_cache
!modo-eval --world-model ... --track mixed --gt-cache /kaggle/working/gt_cache
```

The download needs no token. Every file is checked against the cache's `manifest.json` (SHA-256 and size) and must
open with the expected arrays before it is moved into the cache folder, so a partial or changed file is never used.
The cache keys in the file names still decide what the benchmark uses: entries made with another modo-sim or
MuJoCo version, another policy checkpoint or another scene are not found, and those rollouts are recomputed.

To publish a finished cache, the owner runs `python scripts/gt_cache_sync.py upload /kaggle/working/gt_cache
--repo clickpclick/modo-gt-cache` with a write token in `HF_TOKEN` (a Kaggle secret); the token is not stored.
Nothing is uploaded otherwise.

## Publishing

Notebooks that upload datasets and models to Hugging Face.

| Notebook |
| --- |
| [Publish the LeRobot EnvHub Space](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/publish/kaggle_publish_envhub.ipynb) |
| [Publish the Fidelity Kit to Hugging Face](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/publish/kaggle_publish_fidelity_kit.ipynb) |
| [Publish the LeRobot datasets to Hugging Face](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/publish/kaggle_publish_lerobot.ipynb) |
| [Publish updates to Hugging Face (Space README, policy kit README, Push-L datasets)](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/publish/kaggle_publish_updates.ipynb) |

## Exact environment: the container image

Results can differ in the last digits between MuJoCo, NumPy and PyTorch builds. For each release a container
image with the release's code and the benchmark's pinned MuJoCo build is published to the GitHub Container
Registry, and the release notes give its digest:

```bash
docker pull ghcr.io/clickpclick/modo-sim@sha256:<digest from the release notes>
docker run --rm ghcr.io/clickpclick/modo-sim@sha256:<digest> modo-eval --world-model oracle --seeds 3
docker run --rm -v "$PWD":/out ghcr.io/clickpclick/modo-sim@sha256:<digest> \
    modo-eval --world-model oracle --track mixed --out /out/result.json
```

Pull by digest, not by tag, when you repeat a paper run: the digest names one exact image. The image is the
repository's `Dockerfile` (Python 3.12, headless EGL rendering, the `dev`, `train` and `bench` extras, CPU PyTorch),
built by `.github/workflows/container.yml`. Releases made before the workflow was turned on have no image; build one
from the release's tag with `docker build -t modo-sim .`.

## Batched ground truth on a GPU with MJX [EXPERIMENTAL]

`modo_sim/physics/mjx_backend.py` is a prototype that steps many Push-T start states at once with MJX (MuJoCo in JAX), with the same action rule as `MujocoBackend.step`. The benchmark does not use it, and nothing changes without the extra (`pip install "modo-sim[mjx]"`).

MJX cannot collide a cylinder with a box, so the pusher's cylinder becomes a sphere with the same radius and centre. On that scene, in float64 (seeds 0 to 2, 100 control steps, largest difference over all steps):

| Policy | MJX vs CPU MuJoCo on the sphere scene | Sphere vs cylinder on CPU (what the swap changes) |
|---|---|---|
| hold | identical | identical |
| random | identical | pusher 1.9 cm, block 1 mm, yaw 0.007 rad |
| chase (steers at the block) | block 2.6 mm, yaw 0.071 rad | block 4.5 cm, yaw 1.12 rad |

So MJX reproduces CPU MuJoCo on the same scene, with a small drift once contacts happen. The sphere is not Push-T's pusher, though: contact-rich episodes end elsewhere. MJX ground truth would therefore define a new scene, not Push-T's, until MJX can collide cylinders with boxes.

On CPU, MJX is about 100 times slower than plain MuJoCo: 152 against 15,175 episode steps per second, with a batch of 256 in float32. Its point is a GPU. `research/notebooks/runs/kaggle_mjx_speed_gpu.ipynb` measures it on a T4.

```bash
python -m modo_sim.physics.mjx_backend --compare           # the table above
python -m modo_sim.physics.mjx_backend --speed --batch 1024
```


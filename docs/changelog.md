# Changelog

**Unreleased (0.8.1)**

Fixes from an independent audit of 0.8.0, all about whether the numbers mean what they say:

- Pick-and-place benchmark protocol `pick_place_v1`: policies are ranked by success rate, with `progress` kept as a secondary diagnostic. Both the physics and the imagined rollout stop at the first success (0.8.0 kept stepping after `terminated=True`). Inside the world model, success is the same rule applied to the imagined state; on true states it agrees with the environment on 29 or 30 of 30 start states per policy. Results also record the first-success step per start state, and Spearman, Kendall tau-b, pairwise agreement and MMRV for both scores. The 0.8.0 pick-place results (runs 70, 74) are marked exploratory.
- New `ModoPickPlace-v1`: success also needs the fingers at least 3 cm open, so a cube that is still loosely held no longer counts. `ModoPickPlace-v0` stays registered with the 0.8.0 rule. The pick-place state space now has finite physical bounds (no Gymnasium warnings).
- Training cache: `examples/train_world_model.py` reuses a frame cache only if its manifest (every episode file, in order, and the frame size) matches, and writes caches atomically. Before, a cache holding at least as many episodes was reused even if it came from another data mixture. `--rebuild-cache` forces a rebuild.
- Metrics: `pearson()` returns NaN for constant scores without a NumPy warning; new `kendall_tau_b()` (tie-corrected, checked against SciPy) and `pairwise_agreement(tol=...)`, which leaves near-tied pairs out. The MMRV tie rule is now documented and tested and unchanged, so stored MMRV values stay comparable. Fidelity results also record `metrics_version`, the command and the git commit.
- Follow-up review: the training-cache manifest now stores each episode's SHA-256 (a file changed at the same size triggers a rebuild) and a schema version; pick-place results record the code version, commit, command and the checkpoint's SHA-256 (main Fidelity results now record the checkpoint hash too); a success inside the world model's context frames is counted as a shared success and flagged instead of failing.
- `benchmarks/validate_pick_place_success.py`: the imagined success rule against the physics rule on 80,000 true states (99.91% agreement; 800 of 800 episodes with the same outcome).
- The test suite runs without warnings (83 tests).
- Scope labels: `modo-eval` says its tracks are Push-T only and warns that model classes and checkpoints run code; the RPC server is labelled experimental and not for network use; `ConsistencyWorldModel` is labelled a placeholder.

**0.8.0** (21 December 2026)

Highlights:
- New task `ModoPickPlace-v0`: a two-finger gripper lifts a cube onto a raised platform, so pushing is not enough. Scripted expert (100% success), a `progress` score, an 8-policy benchmark pool with three behaviours, a data collector, and `python -m modo_sim.bench.pick_place_fidelity`. World Model v0 takes `--task pick_place` (4-D actions, hand, finger and cube pose); Push-T checkpoints load unchanged. First world models: Spearman 0.76 to 0.88 on 30 start states; they imagine progress for policies that never touch the cube (Kaggle run 70).
- `modo-eval`: score your own world model in one command.
- Outside world models: `benchmarks/external/jepa_wms_pusht.py` scores Meta's DINO-WM and JEPA-WM in their own Push-T with the same protocol (50 start states: Spearman 0.96 and 1.00; both under-rate the best policy, Kaggle runs 67 and 69).
- Spearman now handles tied scores (see below); three leaderboard rows moved by 0.01, and the frozen-world reference, which gives every policy the same score, now has an undefined Spearman instead of the tie-order artefacts 0.05, -0.38 and -0.57.

Also in this release:
- `FrozenWorld` and the random policy take the action scale and workspace limit from the simulator instead of repeating 0.02 and 0.315.
- `load_world_model("oracle", env_id=...)` gives a clear error for an unknown task; new tests for bad world-model specs.
- README: MuJoCo needs no license or extra setup; every headline number points to its file in `results/`.
- New `modo-eval` command: one command downloads the policy kit, checks a world model, runs the quick, mixed or GPU track, explains wrongly ordered pairs and prints a pre-filled submit link.
- The benchmark code and the Diffusion Policy and BC policy classes moved into the package (`modo_sim.bench`, `modo_sim.policies`), so they work after `pip install`. The scripts in `benchmarks/` and `examples/` still work unchanged.
- `modo_sim.bench.fidelity.run_benchmark()` runs the benchmark from Python and returns the result.
- Result summaries record the Modo version (`modo_version`).
- Spearman now gives tied scores their average rank (as `scipy.stats.spearmanr`). Before, ties were broken by order, which can move Spearman when two policies score exactly the same (for example two policies that never touch the block). Rechecking the 77 stored results: 6 change by more than rounding, all older files (largest: `fidelity_dose_wm_mix20_s2.json` 0.915 -> 0.936, `fidelity_v01_wm_gpu_s2.json` 0.741 -> 0.730).
- An outside world model that declares `privileged = True` is refused (it would receive true simulator states). `MODO_ALLOW_PRIVILEGED=1` allows it for private experiments; such results cannot go on the leaderboard.
- Versions and stability policy in `CONTRIBUTING.md`: what is frozen, what is stable, and how deprecations work.
- `fidelity.py --velocity learned`: a learned velocity estimate for policies inside a world model (`modo_sim.neural.velocity`), and `--world-model oracle-true-velocity` as its reference (Kaggle run 57).
- `benchmarks/real_pusht_track.py` and `scripts/real2sim/dynamics/export_track.py`: score any world model on real Push-T data in one command.
- `benchmarks/cross_data_agreement.py`: does disagreement between world models trained on different data flag wrong scores?
- Results of Kaggle runs 54b to 58: posts track with 80 start states, behaviour cloning with true velocities, real whole-episode test with world models.
- Results of Kaggle runs 63 to 72: 2% expert data is enough for Spearman 0.95 (80 start states); learned start velocity stays opt-in (it lowers six of seven models); all 11 world models on the real Push-T track (1.0 s ahead: 2.8 to 3.3 cm, Modo physics 1.1 cm); the 40% and 2% expert-data results hold on 80 start states, the large-model advantage shrinks there; large dynamics on the posts task lowers the long-horizon block error from 2.0-2.3 cm to 1.7-1.8 cm.

**0.7.0** (16 December 2026)
- Phase 2 gate passed: `examples/imagined_demos.py` collects expert demos inside a world model; a Diffusion Policy trained on them reaches 81% success in MuJoCo (Kaggle run 36).
- Three seeds for every expert-data share from 10% to 80%, three seeds for the Push-L GPU models, Posts datasets (Kaggle runs 25, 29, 33, 34).
- Posts task: Diffusion Policy (42% success) and two seed-1 world models (Kaggle run 27); large world model with 20% expert data now over three seeds, Spearman 0.98 ± 0.01 (Kaggle runs 32 and 35).
- Fidelity Benchmark: bootstrap 95% intervals (`--bootstrap`), a batched world-model API (`--batch`), `benchmarks/check_world_model.py`, and behaviour-cloning policies as a third policy family (`--bc-policies`).
- Seed-count study: 30 start states settle the true ranking; comparing two world models needs about 80 (Kaggle runs 41 and 42).
- `benchmarks/plot_fidelity_scatter.py`: imagined vs true score for every policy, coloured by family.
- Real-to-sim on public real Push-T data (`scripts/real2sim/dynamics/`): fitted Modo physics predicts the real block 1 s ahead to 0.45 cm; an image twin with the real arm cut in trains a pose network that reads partly hidden real frames to 1.42 cm.
- Push-L Colab quickstart, a Windows guide, `CONTRIBUTING.md`, good-first-issue tasks and a security policy.
- The website and the Hugging Face Space sources moved to [CLICKPCLICK/modo-website](https://github.com/CLICKPCLICK/modo-website); the site is now at clickpclick.github.io/modo-website (the old address redirects).

**0.6.0** (13 December 2026)
- Third task, `ModoPushTPosts-v0`: Push-T with four fixed posts; start states are sampled clear of the posts, and Push-T and Push-L start states are unchanged.
- Colab quickstart notebook (`notebooks/colab_quickstart.ipynb`): expert rollout, a dataset episode and a small Fidelity Benchmark in about 10 minutes.
- New results in this README: expert-data dose response up to 80%, a larger dynamics network, hallucination signals on GPU ensembles, and Push-L at GPU scale (Kaggle runs 16 to 24).
- Citation title now matches the technical report.

**0.5.0** (13 December 2026)
- `render_backend="3dgs"` now works: a 3D Gaussian Splatting renderer bound to the pose contract, `.ply` scene I/O and `scripts/make_gs_scene.py`; `scripts/fit_gs_scene.py` learns the splats from multi-view 2D images; `scripts/real2sim/` learns the real T from public robot videos.
- `benchmarks/eval_hallucination.py`: tests whether ensemble disagreement, round-trip and inverse-action signals predict a world model's true error.
- `benchmarks/plot_paper_figures.py`: regenerates the paper figures from `results/`.
- `benchmarks/policy_uncertainty.py` and `benchmarks/dynamics_shift.py`: test whether ensemble disagreement flags wrong policy scores and physics changes (it does not), and `benchmarks/compare_family_bias.py` for per-family scoring bias.
- Second task, `ModoPushL-v0` (L-shaped block), with `--env-id` in the dataset, training, demo and fidelity tools.
- Fidelity Benchmark: scripted-expert policy family (`--expert-eps`), parallel evaluation (`--workers`), public policy kit `clickpclick/modo-fidelity-kit` and a leaderboard (`benchmarks/LEADERBOARD.md`).

**0.4.0** (10 December 2026)
- `action_mode="position"` (absolute pusher targets) next to the default `"delta"`.
- Diffusion Policy baseline: 92% success on 100 unseen seeds (100k steps on a free Kaggle T4).
- World Model v0 (autoencoder, state probe, latent dynamics), trained on CPU and on a free Kaggle T4; a diffusion decoder for its latents (a negative result at this scale).
- Fidelity Benchmark v0.1: matched actions, physics-oracle and frozen-world references, pluggable `WorldModelAPI`, cached ground truth.
- LeRobot: v3 export, two datasets on the Hub, and an EnvHub Space listed in LeRobot's EnvHub collection.
- Technical report draft (`paper/`).

**0.3.0**
- Realistic table friction: the T-block now has Coulomb friction and more damping. Before, it slid 7 to 17 cm after the pusher stopped, like on ice; now it stops within a few millimetres after a gentle push.
- Episode length lowered from 700 to 300 steps; the expert needs a median of 151 steps (was 330).
- Added `modo_sim.make_vec` for vectorized environments.
- Added `modo_sim.data` (random-interaction policy, episode recording) and `scripts/generate_dataset.py`.

**0.2.0**
- Package renamed from `modo` to `modo_sim` (a different PyPI package is already called `modo`). Use `import modo_sim`.
- Pusher actuator gain raised (kp 200 to 800) so a full action moves the pusher about 0.02 m per step, as documented; before, it moved about 0.008 m.
- Success is now coverage-based: the block must cover at least 95% of the target (was: within 0.025 m and 0.15 rad, which allowed about 65% coverage). The `pos_tol` and `angle_tol` arguments are replaced by `success_coverage`.
- Episode length raised from 200 to 700 steps.
- Added `coverage` and `iou` to `info`.
- Added `PushTExpert` (98% success under the new rule), a rewritten demo and a PPO example. The old heuristic demo pushed the block away from the target on most seeds.

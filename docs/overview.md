# What is in Modo

## Status (v0.10.0)

| What | Result |
| --- | --- |
| Tasks | `ModoPushT-v0`, `ModoPushL-v0` and `ModoPushTPosts-v0` (same API, actions, state and success rule), plus `ModoPickPlace-v1` (a simplified gripper on a moving carriage, not an articulated arm; 4-D actions; see [tasks](tasks.md)) |
| Gymnasium compliance | `check_env` passes in `rgb_state` and `state` modes for all four tasks; the test suite runs on Python 3.10 to 3.12 in CI (see the Tests badge for the current count) |
| Speed (one CPU core, Linux; machine-specific) | 3,455 steps/s headless and 35 steps/s with 128 x 128 RGB on a GitHub runner (AMD EPYC 7763, `research/results/perf/`); about 5,700 and 60 on the development machine (not recorded); `benchmarks/perf.py` measures a machine and records it (CPU, cores, versions), and the manual "Speed record" workflow does so on a GitHub runner; `make_vec` runs copies in parallel |
| Scripted expert (`PushTExpert`) | reaches 95% target coverage on 49 of 50 seeds (98%) within 300 steps; median 151 steps |
| Dataset generator | random-interaction and expert episodes; about 1.4 MB and 3.5 s of CPU time per 200-step episode |
| Behaviour cloning baseline | 30 to 34% success on unseen seeds from 1,000 expert demos (see Baselines) |
| Diffusion Policy baseline | 92% success, 0.95 final coverage on 100 unseen seeds (free Kaggle T4, 100k steps; see Baselines) |
| World Model v0 | 1.9 cm T-block error 1 s ahead (GPU model); ranks 12 close GPU policies about as well as exact physics (Spearman 0.78 ± 0.07 over 3 training seeds vs 0.80, 50 seeds), but scores good policies about 0.06 coverage too low |
| Phase 2 gate | a Diffusion Policy trained only on demos imagined in the world model succeeds on 81% of unseen MuJoCo seeds, vs 86% for the same recipe on real demos (see [Phase 2 gate](world-model.md#phase-2-gate-a-policy-trained-inside-the-world-model-tested-in-mujoco-kaggle-run-36)) |
| Fidelity Benchmark, 10-policy mixed pool (Push-T) | best learned world model: Spearman 0.98 ± 0.01 on 30 start states and 0.97 ± 0.03 on 80 (Kaggle runs 75a to 75c), MMRV 0.010 ± 0.005 against MuJoCo (large dynamics network, 20% expert data, three seeds); expert data raises ranking from 0.85 with random play only; the curve is highest at 30 to 40% expert data, but with three seeds per setting the drop at 60 to 80% is not yet clear of seed noise (see [How much expert data?](benchmark/results.md#how-much-expert-data-kaggle-runs-9-10-16-23-and-29)) |
| Benchmark protocol | Fidelity Protocol 1.0 (`--protocol 1.0`, the default since 0.9.0: the v0.2 rollouts plus core metrics) keeps each policy in step with physics; v0.1 (`--protocol matched`, the default up to 0.8.1) restarts it when imagination begins. The leaderboard's first table uses Protocol 1.0; its older tables and most published numbers use v0.1 |
| PPO (Stable-Baselines3), 100k steps | runs with no Modo-specific code; final distance 0.129 m vs 0.131 m for random actions (not learned at this budget) |

Numbers come from `examples/demo_rollout.py --eval 50` and `training/train_ppo.py`. Speeds will differ on other machines.

## How mature each part is

| Part | Label | Meaning |
| --- | --- | --- |
| Push-T, Push-L and posts environments, data tools, Diffusion Policy and BC baselines | Supported | Installed with the package, documented, tested in CI |
| Fidelity Benchmark on Push-T (`modo-eval`, `benchmarks/fidelity.py`) | Supported | Stable API and frozen tracks (see CONTRIBUTING) |
| World Model v0 | Demonstrated | A deterministic latent baseline; results are for the stated tasks, data and seeds |
| Pick-and-place task and its benchmark (`pick_place_v1`) | Experimental | Simplified gripper; success-based results in runs 76 and 77, and three training seeds per world model in runs 77, 80a and 80b |
| Outside world models (DINO-WM, JEPA-WM) | Demonstrated | Run in their own pymunk Push-T; not comparable with the MuJoCo tracks |
| Real Push-T track | Demonstrated | Offline check on recorded public data; not a hardware policy-ranking test |
| Uncertainty signals (ensembles, cross-data agreement) | Experimental | Correlate with some errors; not calibrated, and near chance at detecting changed physics |
| 3D Gaussian Splatting renderer | Experimental | Optional visual backend; does not change the physics |
| RPC server | Example only (`examples/rpc_server.py`, not installed) | Not for network use; `modo_sim.env.rpc_server` is a deprecated shim |
| `ConsistencyWorldModel` | Planned | Placeholder interface only |
| Articulated robot arms, real-robot policy ranking | Planned | Not in Modo yet |

## Architecture

```text
modo-sim/
├── modo_sim/                    # the package (pip install modo-sim)
│   ├── env/                     # Push-T, Push-L, posts (base_env.py), pick-and-place (pick_place.py)
│   ├── physics/                 # MuJoCo wrapper, pose contract, coverage/IoU; scene XMLs in assets/
│   ├── render/                  # MuJoCo and 3D Gaussian Splatting renderers
│   ├── neural/                  # World Model v0, velocity estimator, diffusion decoder
│   ├── policies/                # Diffusion Policy and behaviour-cloning policy classes
│   ├── bench/                   # Fidelity Benchmark, world-model API and checker, pick-and-place benchmark
│   ├── integrations/lerobot/    # LeRobot environment wrapper
│   ├── experts.py, data.py, vector.py, cli.py (modo-eval)
├── benchmarks/                  # benchmark runners, analyses (uncertainty, family bias, real track), leaderboard
├── training/                    # data collection and training: PPO, BC, Diffusion Policy, world models
├── examples/                    # demo_rollout.py, imagined_demos.py
├── scripts/                     # LeRobot export, 3DGS scenes, real2sim/, result summaries
├── research/
│   ├── results/                 # raw result of every run, by task: push_t, push_l, posts, pick_place, external, real, render, analysis
│   ├── notebooks/               # quickstarts and runs/ (the exact notebook of every run, pinned to its commit)
│   ├── paper/                   # technical report
│   └── scenes/                  # fitted 3DGS scenes (.ply)
├── cards/                       # Hugging Face dataset, model and policy-kit cards
├── docs/                        # documentation and website pages
└── tests/
```

**Key contracts**

- **Pose contract:** `env.unwrapped.get_object_poses()` returns `{"pusher": {...}, "t_block": {...}}`, each with `position` (3,) and `quaternion` (4,) as `[w, x, y, z]`. A 3DGS renderer binds Gaussian clouds to these poses.
- **3DGS observations (`obs_mode="rgb_gs"`, [EXPERIMENTAL], issue #163):** `gym.make("ModoPushT-v0", obs_mode="rgb_gs", gs_scene="research/scenes/push_t_fitted.ply")` returns the same `{"rgb", "state"}` observation as `rgb_state`, with `rgb` rendered from the given fitted scene. It needs PyTorch and fails with a clear message without it or without a scene file; default rendering does not change.
- **Swappable renderer:** `gym.make("ModoPushT-v0", render_backend="3dgs")` renders the same scene with 3D Gaussian Splatting instead of MuJoCo, with no API change. The Gaussians are built from the MuJoCo geoms (or loaded from a standard 3DGS `.ply`, see `scripts/make_gs_scene.py`) and move with the pose contract; about 0.045 s per 128×128 frame on one CPU thread. Over three 106 to 299-step expert episodes the T-block in the 3DGS frame overlaps the MuJoCo one at IoU 0.82 to 0.83 with no drift (first vs last 20 steps: 0.81 to 0.84 both) and its centre stays within 1.1 px (`research/results/render/gs_vs_mujoco_drift.json`). **Splats learned from 2D images:** `scripts/fit_gs_scene.py` does the actual 3DGS training step. It photographs the static table scene, the T-block and the pusher each from 36 viewpoints (96×96, other movable objects hidden, segmentation masks as mattes), fits Gaussians to the photos from random points with a differentiable rasterizer (`modo_sim/render/gs_fit.py`, CPU, no geometry read from the simulator), moves each object's Gaussians into its body frame and writes one `.ply` (`research/scenes/push_t_fitted.ply`, 8,430 Gaussians, 12 minutes on two CPU cores). Held-out views: 25.6 dB (table scene), 31.0 dB (T-block), 34.1 dB (pusher). Against MuJoCo's own camera over three expert episodes the learned scene scores 18.1 dB PSNR and 0.914 T-block mask IoU, against 13.6 dB and 0.829 for the procedural scene, with no drift (IoU 0.89 to 0.92 in the first 20 steps, 0.92 to 0.95 in the last 20). It misses the table's checker texture at this resolution and the moving shadows, since splats are unlit (`research/results/render/gs_fitted_eval.json`, `research/results/render/gs_fitted_vs_mujoco.png`: MuJoCo, procedural, learned). **A real T from public robot videos (real-to-sim, no capture needed):** `scripts/real2sim/` takes the real Push-T demonstrations recorded for Diffusion Policy (UR5 robot, 3D-printed red T, one fixed camera; the Open X-Embodiment copy on Google Cloud), with no camera calibration given. It segments the red T, then jointly fits the camera (position, angle, focal length) and the T's planar pose in every frame by matching rendered silhouettes of Modo's T to the masks (87 frames, silhouette IoU 0.62 at 80×60), fits a colour to each of 4,667 surface points from 44 frames, and checks on 43 held-out frames: re-rendered T pixels match the real ones at 28.2 dB PSNR, with silhouette IoU 0.53 at full 320×240 resolution (`research/results/real/real_t_appearance_eval.json`, `research/results/real/real_t_rerender.png`: real frame and re-rendered T). The real T's splats then replace Modo's T in `research/scenes/push_t_real_t.ply`, so `render_backend="3dgs"` shows the real 3D-printed T moving under MuJoCo physics (`research/results/render/gs_real_t_in_modo.png`: MuJoCo, learned scene, real T). Limits: the T is a uniform matte red, so learned colours beat one flat colour by only 0.1 dB; poses come from 4-pixel-coarse silhouettes; and the camera only sees the T from one elevation.
- **Scripted expert:** `PushTExpert(env.unwrapped.backend)` reads true simulator state and plans pushes in a scratch copy of the simulation. Use it for demos and demonstration datasets, not as a learned baseline.

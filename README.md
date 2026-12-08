# Modo (`modo-sim`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24980992.svg)](https://doi.org/10.5281/zenodo.24980992)

**Modo** is an open-source hybrid neuro-physical simulator for reinforcement learning and embodied-AI research. You bring the model; Modo provides the world through a standard Gymnasium API.

Created and maintained by **Priyanshu Yadav** ([@CLICKPCLICK](https://github.com/CLICKPCLICK)).

![A scripted expert solving ModoPushT-v0](demo_rollout.gif)

The current release ships one task, **ModoPushT-v0**: push a T-shaped block onto a target pose with a planar pusher, in MuJoCo. It runs on a laptop CPU and has clean hooks for the parts that come next: a 3D Gaussian Splatting renderer, a learned world model, and remote rollouts.

## Status (v0.3.0)

| What | Result |
| --- | --- |
| Gymnasium compliance | `check_env` passes in `rgb_state` and `state` modes; 14 tests pass |
| Speed (one CPU core, Linux) | about 5,700 steps/s headless (state only); about 60 steps/s with 128 x 128 RGB; `make_vec` runs copies in parallel |
| Scripted expert (`PushTExpert`) | reaches 95% target coverage on 49 of 50 seeds (98%) within 300 steps; median 151 steps |
| Dataset generator | random-interaction and expert episodes; about 1.4 MB and 3.5 s of CPU time per 200-step episode |
| Behaviour cloning baseline | 30 to 34% success on unseen seeds from 1,000 expert demos (see Baselines) |
| PPO (Stable-Baselines3), 100k steps | runs with no Modo-specific code; final distance 0.129 m vs 0.131 m for random actions (not learned at this budget) |

Numbers come from `examples/demo_rollout.py --eval 50` and `examples/train_ppo.py`. Speeds will differ on other machines.

## Install

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"            # add ",train" for the PPO example
pytest
```

## Use

```python
import gymnasium as gym
import modo_sim  # registers "ModoPushT-v0"

env = gym.make("ModoPushT-v0", obs_mode="state")      # or "rgb_state" for 128x128 images
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
print(info["coverage"], info["iou"], info["is_success"])
env.close()
```

Run the demo (FPS benchmark, GIF of a solved episode, expert success rate):

```bash
python examples/demo_rollout.py --eval 20
```

Train PPO with an off-the-shelf library:

```bash
pip install -e ".[train]"
python examples/train_ppo.py --timesteps 100000
```

## Baselines

Behaviour cloning (`examples/train_bc.py`): a 3-layer MLP (512 units) learns state to action from the 1,000 expert demonstrations on Hugging Face (`pusht_expert`, 958 successful episodes, 90/10 train/validation split), then is tested on 50 seeds that are not in the dataset (100000 to 100049).

| Policy | Success (95% coverage) | Mean final coverage |
| --- | --- | --- |
| `PushTExpert` (privileged planner) | 98% | n/a |
| BC, 250 epochs | 34% | 0.81 |
| BC, 120 epochs | 30% | 0.82 |
| BC, 40 epochs | 14% | 0.68 |
| BC with action chunking (predict 4, execute 1), 60 epochs | 16% | 0.67 |
| BC with action chunking (predict 8, execute 4), 40 epochs | 6% | 0.66 |

The simple MLP gets the block close to the target but rarely finishes the last precise adjustments. Longer training helps until the model starts to overfit (validation loss rises after about 120 epochs). Action chunking hurts here: the expert takes different actions in the same state depending on its plan, and a mean-squared-error model averages them. Policies that model several possible actions, such as Diffusion Policy, are the natural next baseline. With 50 test seeds, each result has an uncertainty of roughly plus or minus 6 points.

```bash
pip install -e ".[train]"
hf download clickpclick/modo-pusht --repo-type dataset --include "pusht_expert/*" --local-dir data
python examples/train_bc.py --data data/pusht_expert --epochs 120
```

### Diffusion Policy (in progress)

`examples/train_diffusion.py` is a compact, dependency-free re-implementation of the CNN Diffusion Policy (Chi et al., 2023) with the paper's Push-T settings: observation horizon 2, 16 predicted actions, 8 executed, 100 DDPM steps for training and 16 DDIM steps at test time, EMA weights. It uses **position actions** (`ModoPushT-v0(action_mode="position")`), which the paper found far better than velocity control; the expert's delta actions are converted exactly with `MujocoBackend.delta_to_position`. Evaluation reports Modo's success rule (coverage at least 0.95) and the paper-style score (maximum coverage during the episode).

Diffusion models need long training on a GPU. Run `notebooks/kaggle_diffusion_policy.ipynb` on a free Kaggle T4; it trains for 100k steps, saves a checkpoint every 10k steps and evaluates each one on 100 unseen seeds. Results will be added here.

```bash
python examples/train_diffusion.py --data data/pusht_expert --steps 100000 --ckpt-every 10000
python examples/train_diffusion.py --eval-ckpts dp_pusht_state_step*.pt --eval-episodes 100
```

## Vectorized environments

Run many copies at once for faster training and data collection:

```python
import modo_sim

if __name__ == "__main__":  # needed for "async" on Windows and macOS
    envs = modo_sim.make_vec(num_envs=8, vectorization_mode="async", obs_mode="rgb_state")
    obs, info = envs.reset(seed=0)            # obs["rgb"] has shape (8, 128, 128, 3)
    obs, reward, terminated, truncated, info = envs.step(envs.action_space.sample())
    envs.close()
```

`"async"` puts each copy in its own process and pays off for image observations; for cheap state-only runs, `"sync"` is often as fast.

## Datasets

Recorded datasets are published at [huggingface.co/datasets/clickpclick/modo-pusht](https://huggingface.co/datasets/clickpclick/modo-pusht).

`scripts/generate_dataset.py` records episodes in parallel, one compressed `.npz` file per episode (1,000 per `chunk_XXX` folder) (`rgb`, `state`, `action`, `reward`, `coverage`, `success`, `seed`) plus a `metadata.json`:

```bash
# World-model training data: 10,000 random-interaction episodes of 200 steps
python scripts/generate_dataset.py --policy random --episodes 10000 --workers 8 --out data/pusht_random

# Imitation-learning data: solved expert demonstrations
python scripts/generate_dataset.py --policy expert --episodes 1000 --workers 8 --out data/pusht_expert
```

| Policy | What it does | Pilot run (2 CPU cores) |
| --- | --- | --- |
| `random` | scripted pushes that move the block around the table while keeping it in view | 40 episodes in 1.4 min; block moving in 31% of steps; 1.4 MB per episode |
| `expert` | `PushTExpert` solving the task | 10 episodes in 1.1 min; 100% success |

At that rate, 10,000 random episodes take about 1.5 hours on an 8-core PC and about 14 GB of disk. Every episode is reproducible from its seed, and an interrupted run resumes where it stopped. Load one with `modo_sim.data.load_episode(path)`.

### LeRobot format

`scripts/export_lerobot.py` converts the episodes into a [LeRobot](https://github.com/huggingface/lerobot) v3 dataset (128x128 video, pusher position, full 11-D state, position and delta actions, reward, coverage, success), so LeRobot's own policies can train on Modo data directly:

```bash
pip install "lerobot[dataset]"
python scripts/export_lerobot.py --src data/pusht_expert --repo-id <user>/modo-pusht-expert-lerobot [--push]
```

## Task definition: ModoPushT-v0

| Item | Value |
| --- | --- |
| Action | `Box(-1, 1, (2,))`. `action_mode="delta"` (default): pusher move, 1.0 = 0.02 m per step. `action_mode="position"`: absolute pusher target, [-1, 1] spans the workspace (&plusmn;0.315 m) |
| Control rate | 50 Hz (10 physics substeps of 2 ms) |
| Episode length | 300 steps (6 s simulated) |
| Table friction | the block has Coulomb friction, so it stops within a few millimetres after a gentle push ends |
| Observation, `state` | 11 values: pusher x, y, vx, vy; T x, y, cos yaw, sin yaw, vx, vy, yaw rate |
| Observation, `rgb_state` | the state plus a 128 x 128 RGB image from an overhead camera |
| Reward | minus T-to-target distance, plus an orientation bonus in [0, 0.5], plus 10 on success |
| Success | the block covers at least 95% of the target area (`success_coverage=0.95`, adjustable) |
| Extra metrics in `info` | `coverage` (share of the target area covered by the block) and `iou` |

Success uses the same coverage rule as most Push-T benchmarks. For scale: a block shifted 1 cm, or turned about 9 degrees, from the target covers under 90% of it. Pass `success_coverage=0.9` to `gym.make` for an easier variant.

## Architecture

```text
modo-sim/
├── modo_sim/
│   ├── env/
│   │   ├── base_env.py          # ModoEnv / ModoPushTEnv ("ModoPushT-v0")
│   │   └── rpc_server.py        # JSON-over-HTTP RPC stub for remote rollouts
│   ├── physics/
│   │   ├── mujoco_backend.py    # Deterministic MuJoCo wrapper, pose contract, coverage/IoU
│   │   └── assets/push_t.xml    # Self-contained Push-T scene (primitives only)
│   ├── render/
│   │   └── gs_renderer.py       # BaseRenderer, MuJoCoRenderer, GaussianSplatRenderer stub
│   ├── neural/
│   │   └── __init__.py          # ConsistencyWorldModel stub (Phase 2)
│   ├── experts.py               # PushTExpert: privileged push-primitive planner
│   ├── data.py                  # RandomInteractionPolicy, collect_episode, load_episode
│   └── vector.py                # make_vec: batched environments
├── examples/
│   ├── demo_rollout.py          # FPS benchmark, solved-episode GIF, expert success rate
│   ├── train_ppo.py             # Stable-Baselines3 PPO, no Modo-specific glue
│   └── train_bc.py              # Behaviour cloning baseline on the expert demos
├── scripts/
│   └── generate_dataset.py      # Parallel dataset generation
└── tests/
    └── test_env.py
```

**Key contracts**

- **Pose contract:** `env.unwrapped.get_object_poses()` returns `{"pusher": {...}, "t_block": {...}}`, each with `position` (3,) and `quaternion` (4,) as `[w, x, y, z]`. A 3DGS renderer binds Gaussian clouds to these poses.
- **Swappable renderer:** `gym.make("ModoPushT-v0", render_backend="mujoco")` today; `"3dgs"` later, with no API change.
- **Scripted expert:** `PushTExpert(env.unwrapped.backend)` reads true simulator state and plans pushes in a scratch copy of the simulation. Use it for demos and demonstration datasets, not as a learned baseline.

## Roadmap

| Phase | When | What | Gate |
| --- | --- | --- | --- |
| 0 | Dec 2026 | MuJoCo Push-T, pose contract, stubs | Done |
| 1 | Dec 2026 | Done: public repo, expert, PPO and BC baselines, vectorised envs, dataset generator, 10k random + 1k expert episodes on Hugging Face, Zenodo DOI | Anyone can install, train and download data (passed) |
| 1.5 | Feb 2027 | Gaussian Splatting visuals bound to the pose contract | 3DGS replays a MuJoCo rollout without drift |
| 2 | Feb to Apr 2027 | Consistency world model trained on Modo data | A policy trained inside it works in MuJoCo |
| 3 | Apr to May 2027 | Modo Benchmark v1 and technical report | Simulator scores predict real scores |

## Headless rendering (`MUJOCO_GL`)

- **Windows:** in a normal desktop session MuJoCo uses the native OpenGL context automatically. For headless or CI runs, set `MUJOCO_GL=osmesa` (with OSMesa available) or use `obs_mode="state"`.
- **Linux headless / SSH / Docker:** `export MUJOCO_GL=egl` (GPU) or `export MUJOCO_GL=osmesa` (CPU) before starting Python.

## Changelog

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

## Citation

If you use Modo in research, please cite it. The DOI [10.5281/zenodo.24980992](https://doi.org/10.5281/zenodo.24980992) always points to the latest version; v0.3.0 itself is [10.5281/zenodo.24980993](https://doi.org/10.5281/zenodo.24980993). GitHub's "Cite this repository" button uses [`CITATION.cff`](CITATION.cff); in BibTeX:

```bibtex
@software{yadav2026modo,
  author  = {Yadav, Priyanshu},
  title   = {Modo: an open-source hybrid neuro-physical simulator for embodied AI},
  year    = {2026},
  version = {0.3.0},
  url     = {https://github.com/CLICKPCLICK/modo-sim},
  doi     = {10.5281/zenodo.24980992}
}
```

## License and attribution

Copyright 2026 Priyanshu Yadav. Licensed under the Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).

You are free to use, modify and redistribute Modo, including commercially. If you redistribute it or a work based on it, the licence requires you to keep the copyright notices and the attribution in [NOTICE](NOTICE). The licence does not grant rights to the name "Modo" or the author's name: forks must not present themselves as the official Modo project.

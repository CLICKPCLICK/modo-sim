# Modo (`modo-sim`)

**Modo** is an open-source hybrid neuro-physical simulator for reinforcement learning and embodied-AI research. You bring the model; Modo provides the world through a standard Gymnasium API.

Created and maintained by **Priyanshu Yadav** ([@CLICKPCLICK](https://github.com/CLICKPCLICK)).

![A scripted expert solving ModoPushT-v0](demo_rollout.gif)

The current release ships one task, **ModoPushT-v0**: push a T-shaped block onto a target pose with a planar pusher, in MuJoCo. It runs on a laptop CPU and has clean hooks for the parts that come next: a 3D Gaussian Splatting renderer, a learned world model, and remote rollouts.

## Status (v0.2.0)

| What | Result |
| --- | --- |
| Gymnasium compliance | `check_env` passes in `rgb_state` and `state` modes; 11 tests pass |
| Speed (one CPU core, Linux) | about 8,000 steps/s headless (state only); about 60 steps/s with 128 x 128 RGB |
| Scripted expert (`PushTExpert`) | reaches 95% target coverage on 49 of 50 seeds (98%) within 700 steps; median about 330 steps |
| PPO (Stable-Baselines3), 100k steps | runs with no Modo-specific code; final distance 0.141 m vs 0.176 m for random actions (not solved at this budget) |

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

## Task definition: ModoPushT-v0

| Item | Value |
| --- | --- |
| Action | `Box(-1, 1, (2,))`: planar pusher move; 1.0 = 0.02 m per step |
| Control rate | 50 Hz (10 physics substeps of 2 ms) |
| Episode length | 700 steps (14 s simulated) |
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
│   └── experts.py               # PushTExpert: privileged push-primitive planner
├── examples/
│   ├── demo_rollout.py          # FPS benchmark, solved-episode GIF, expert success rate
│   └── train_ppo.py             # Stable-Baselines3 PPO, no Modo-specific glue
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
| 1 | Dec 2026 to Jan 2027 | Public repo, expert, PPO example, vectorised envs, 10k-episode dataset on Hugging Face | Anyone can install, train and download data |
| 1.5 | Feb 2027 | Gaussian Splatting visuals bound to the pose contract | 3DGS replays a MuJoCo rollout without drift |
| 2 | Feb to Apr 2027 | Consistency world model trained on Modo data | A policy trained inside it works in MuJoCo |
| 3 | Apr to May 2027 | Modo Benchmark v1 and technical report | Simulator scores predict real scores |

## Headless rendering (`MUJOCO_GL`)

- **Windows:** in a normal desktop session MuJoCo uses the native OpenGL context automatically. For headless or CI runs, set `MUJOCO_GL=osmesa` (with OSMesa available) or use `obs_mode="state"`.
- **Linux headless / SSH / Docker:** `export MUJOCO_GL=egl` (GPU) or `export MUJOCO_GL=osmesa` (CPU) before starting Python.

## Changelog

**0.2.0**
- Package renamed from `modo` to `modo_sim` (a different PyPI package is already called `modo`). Use `import modo_sim`.
- Pusher actuator gain raised (kp 200 to 800) so a full action moves the pusher about 0.02 m per step, as documented; before, it moved about 0.008 m.
- Success is now coverage-based: the block must cover at least 95% of the target (was: within 0.025 m and 0.15 rad, which allowed about 65% coverage). The `pos_tol` and `angle_tol` arguments are replaced by `success_coverage`.
- Episode length raised from 200 to 700 steps.
- Added `coverage` and `iou` to `info`.
- Added `PushTExpert` (98% success under the new rule), a rewritten demo and a PPO example. The old heuristic demo pushed the block away from the target on most seeds.

## Citation

If you use Modo in research, please cite it. GitHub's "Cite this repository" button uses [`CITATION.cff`](CITATION.cff); in BibTeX:

```bibtex
@software{yadav2026modo,
  author  = {Yadav, Priyanshu},
  title   = {Modo: an open-source hybrid neuro-physical simulator for embodied AI},
  year    = {2026},
  version = {0.2.0},
  url     = {https://github.com/CLICKPCLICK/modo-sim}
}
```

## License and attribution

Copyright 2026 Priyanshu Yadav. Licensed under the Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).

You are free to use, modify and redistribute Modo, including commercially. If you redistribute it or a work based on it, the licence requires you to keep the copyright notices and the attribution in [NOTICE](NOTICE). The licence does not grant rights to the name "Modo" or the author's name: forks must not present themselves as the official Modo project.

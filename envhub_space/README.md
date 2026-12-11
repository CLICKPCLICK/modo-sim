---
title: Modo Push-T
emoji: 🤖
colorFrom: indigo
colorTo: green
sdk: static
app_file: index.html
license: apache-2.0
library_name: lerobot
tags: [lerobot, envhub, robotics, simulation, gymnasium, mujoco, push-t]
short_description: MuJoCo Push-T for LeRobot EnvHub, from Modo
---

# Modo Push-T (`ModoPushT-v0`)

A MuJoCo version of the Push-T task for [LeRobot EnvHub](https://huggingface.co/docs/lerobot/envhub), from [Modo (modo-sim)](https://github.com/CLICKPCLICK/modo-sim), an open-source robot-learning simulator by Priyanshu Yadav (Apache-2.0).

A round pusher moves a T-shaped block across a table with friction until the block covers a fixed target.

![Scripted expert, two seeds](assets/expert_rollout.gif)

| | |
| --- | --- |
| `observation.image` | 128x128 overhead camera (`pixels`) |
| `observation.state` | pusher x, y in metres (`agent_pos`) |
| `observation.environment_state` | optional 11-D state: pusher x, y, vx, vy; block x, y, cos yaw, sin yaw, vx, vy, yaw rate |
| `action` | `position` (default): pusher target in [-1, 1], workspace ±0.315 m; `action_mode="delta"`: a move of up to 0.02 m per step |
| control rate / episode length | 50 Hz / 300 steps |
| success | `info["is_success"]`: the block covers at least 95% of the target |
| metrics | `info["metrics"]`: final `coverage` and `iou` |

`obs_type` is one of `pixels_agent_pos` (default), `pixels`, `environment_state_agent_pos`, `pixels_environment_state_agent_pos`.

## Use it with LeRobot

Read `env.py` and `requirements.txt` first: loading an EnvHub environment runs its code. Pin a commit of this Space for experiments.

```bash
pip install -r https://huggingface.co/spaces/clickpclick/modo-pusht-env/resolve/main/requirements.txt

MUJOCO_GL=egl lerobot-eval --policy.path=<checkpoint> \
  --env.type=envhub --env.hub_path=clickpclick/modo-pusht-env@<commit> \
  --env.trust_remote_code=true --eval.n_episodes=50
```

```python
from lerobot.envs import make_env

envs = make_env("clickpclick/modo-pusht-env", n_envs=4, trust_remote_code=True)
env = envs["ModoPushT-v0"][0]
obs, info = env.reset(seed=0)
```

Options go through `--env.make_env_kwargs`, for example `'{"obs_type": "pixels_environment_state_agent_pos"}'`.

## Baseline: LeRobot Diffusion Policy

LeRobot's Diffusion Policy (`--policy.type=diffusion`, 2-frame history, 128×128 image plus pusher position, crop 112×112, 40k steps at batch 64 on one Kaggle T4), trained on `clickpclick/modo-pusht-expert-lerobot-pixels` and evaluated on this Space with `lerobot-eval` (50 episodes, seeds from 100000): **68% success (34/50, 95% CI 54–79%)**. Checkpoint: [`clickpclick/modo-pusht-diffusion`](https://huggingface.co/clickpclick/modo-pusht-diffusion). For comparison, Modo's own state-based Diffusion Policy reaches 92% and the scripted expert 98%.

## Datasets

1,000 scripted-expert episodes (958 successful, 158,805 frames at 50 fps) in LeRobot v3 format:

- [`clickpclick/modo-pusht-expert-lerobot-pixels`](https://huggingface.co/datasets/clickpclick/modo-pusht-expert-lerobot-pixels): image and pusher position, for the default `obs_type`;
- [`clickpclick/modo-pusht-expert-lerobot`](https://huggingface.co/datasets/clickpclick/modo-pusht-expert-lerobot): the same plus `observation.environment_state` (privileged state).

## About Modo

Modo pairs this simulator with a learned world model and a fidelity benchmark that checks whether a world model ranks policies the way physics does. Code, results and the technical report: https://github.com/CLICKPCLICK/modo-sim

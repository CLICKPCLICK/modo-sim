# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""LeRobot EnvHub entry point for ``ModoPushT-v0``.

LeRobot loads this file from a local folder or a Hub repository, with no change to
LeRobot itself::

    lerobot-eval --env.type=envhub --env.trust_remote_code=true \\
        --env.hub_path="$(python -m modo_sim.integrations.lerobot)" \\
        --env.make_env_kwargs='{"obs_type": "pixels_agent_pos"}' \\
        --policy.path=<checkpoint>

It needs ``modo-sim`` installed (``requirements.txt`` next to this file). Options in
``--env.make_env_kwargs`` are those of ``ModoPushTLeRobotEnv``: ``obs_type``,
``action_mode``, ``observation_width``/``observation_height``, ``success_coverage``,
``max_episode_steps``, ``task_description``, and ``task`` (any of ``TASK_SPECS``: ModoPushT-v0, ModoPushL-v0,
ModoPushTPosts-v0, ModoPushU-v0, ModoPushTContact-v0, ModoPushTGoal-v0, ModoPickPlace-v1; default ModoPushT-v0).
"""

from __future__ import annotations

from functools import partial
from typing import Any

import gymnasium as gym

from modo_sim.integrations.lerobot import TASK
from modo_sim.integrations.lerobot import make_env as _make_single_env
from modo_sim.integrations.lerobot import sim_settings as _sim_settings


def sim_settings(task: str = TASK, **make_env_kwargs: Any) -> dict[str, Any]:
    """How LeRobot describes the env (fps 50, control mode, names, robot type, feature shapes)."""
    return _sim_settings(task, **make_env_kwargs)


# LeRobot 0.7 reads this dict instead of sim_settings (it has no ``features`` key there).
LEROBOT_SIM = {key: value for key, value in _sim_settings(TASK).items() if key != "features"}


def make_env(n_envs: int = 1, use_async_envs: bool = False, **kwargs: Any) -> dict[str, dict[int, gym.vector.VectorEnv]]:
    """The EnvHub entry point: ``{task: {0: vector env of n_envs envs}}`` (``task`` defaults to ModoPushT-v0)."""
    task = kwargs.pop("task", None) or TASK
    factory = partial(_make_single_env, task, **kwargs)
    vector_cls = gym.vector.AsyncVectorEnv if use_async_envs else gym.vector.SyncVectorEnv
    return {task: {0: vector_cls([factory] * n_envs)}}

# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Train and evaluate LeRobot policies on ``ModoPushT-v0``.

Three ways in, from most to least integrated:

1. LeRobot's built-in ``modo`` env (proposed upstream), once available::

       lerobot-eval --env.type=modo --policy.path=<checkpoint>

2. EnvHub, with any LeRobot that supports it and no change to LeRobot. The folder
   ``envhub_path()`` holds an ``env.py`` that LeRobot loads like a Hub repository::

       lerobot-eval --env.type=envhub --env.trust_remote_code=true \\
           --env.hub_path="$(python -m modo_sim.integrations.lerobot)" --policy.path=<checkpoint>

3. Plain Gymnasium, for your own loops::

       import gymnasium as gym, modo_sim.integrations.lerobot
       env = gym.make("modo_sim/ModoPushT-LeRobot-v0", obs_type="pixels_agent_pos")

Datasets for training come from ``scripts/export_lerobot.py``; their keys, units,
action convention (``action_mode="position"``) and fps (50) match this env. A policy
reads every ``observation.*`` key of its dataset: evaluate one trained on the full export
(with ``observation.environment_state``) with ``obs_type="pixels_environment_state_agent_pos"``,
and one trained on a ``--no-env-state`` export with the default ``"pixels_agent_pos"``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from gymnasium.envs.registration import register, registry

from modo_sim.integrations.lerobot.env import (
    ACTION_NAMES,
    ENV_STATE_NAMES,
    EPISODE_LENGTH,
    FPS,
    IMAGE_SIZE,
    OBS_TYPES,
    ROBOT_TYPE,
    STATE_NAMES,
    TASK,
    TASK_SPECS,
    TASK_DESCRIPTION,
    ModoPushTLeRobotEnv,
    lerobot_features,
    sim_settings,
)

GYM_ID = "modo_sim/ModoPushT-LeRobot-v0"

if GYM_ID not in registry:
    register(
        id=GYM_ID,
        entry_point="modo_sim.integrations.lerobot.env:ModoPushTLeRobotEnv",
        max_episode_steps=EPISODE_LENGTH,
    )


def make_env(task: str = TASK, **kwargs: Any) -> ModoPushTLeRobotEnv:
    """Build one env for LeRobot. ``kwargs`` are ``ModoPushTLeRobotEnv`` options.

    ``episode_length`` is accepted as an alias of ``max_episode_steps`` (LeRobot's
    config name), and ``instruction`` of ``task_description``; a ``None`` value keeps the default.
    """
    if task not in TASK_SPECS:
        raise ValueError(f"Unknown Modo task {task!r}; available: {sorted(TASK_SPECS)}")
    kwargs = dict(kwargs)
    for alias, name in (("episode_length", "max_episode_steps"), ("instruction", "task_description")):
        value = kwargs.pop(alias, None)
        if value is not None:
            kwargs[name] = value
    kwargs = {key: value for key, value in kwargs.items() if value is not None or key == "render_mode"}
    if task != TASK:
        kwargs["task"] = task
    return ModoPushTLeRobotEnv(**kwargs)


def envhub_path() -> Path:
    """Folder with the EnvHub ``env.py``: pass it as ``--env.hub_path`` (with ``--env.trust_remote_code=true``)."""
    return Path(__file__).resolve().parent / "envhub"


__all__ = [
    "ACTION_NAMES",
    "ENV_STATE_NAMES",
    "EPISODE_LENGTH",
    "FPS",
    "GYM_ID",
    "IMAGE_SIZE",
    "OBS_TYPES",
    "ROBOT_TYPE",
    "STATE_NAMES",
    "TASK",
    "TASK_SPECS",
    "TASK_DESCRIPTION",
    "ModoPushTLeRobotEnv",
    "envhub_path",
    "lerobot_features",
    "make_env",
    "sim_settings",
]

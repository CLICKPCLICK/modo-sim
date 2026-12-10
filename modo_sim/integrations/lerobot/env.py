# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""``ModoPushT-v0`` with LeRobot's observation, action and success conventions.

LeRobot runs any Gymnasium env whose observation is a dict of ``pixels`` (HWC uint8),
``agent_pos`` and, optionally, ``environment_state``, whose action is a 1-D ``Box``,
and which reports ``info["is_success"]`` on every step. It maps those keys to
``observation.image``, ``observation.state`` and ``observation.environment_state``.

The keys match the LeRobot export of the Modo datasets (``scripts/export_lerobot.py``),
so a policy trained on that dataset can be evaluated here as is:

=====================  ===================================  ==============================
env key                LeRobot key                          value
=====================  ===================================  ==============================
``pixels``             ``observation.image``                128x128 RGB from ``top_cam``
``agent_pos``          ``observation.state``                pusher x, y (m)
``environment_state``  ``observation.environment_state``    full 11-D Modo state
action                 ``action``                           pusher target in [-1, 1]
                                                            (``action_mode="position"``)
=====================  ===================================  ==============================

LeRobot needs no import of its own here: this module only depends on Modo.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from modo_sim.env.base_env import ModoPushTEnv

TASK = "ModoPushT-v0"
FPS = 50  # 10 MuJoCo substeps of 2 ms per step
EPISODE_LENGTH = 300
TASK_DESCRIPTION = "Push the T-shaped block into the target zone."
ROBOT_TYPE = "modo_pusher"
IMAGE_SIZE = 128

STATE_NAMES = ("pusher_x", "pusher_y")
ENV_STATE_NAMES = (
    "pusher_x", "pusher_y", "pusher_vx", "pusher_vy",
    "t_x", "t_y", "t_cos_yaw", "t_sin_yaw", "t_vx", "t_vy", "t_wz",
)
ACTION_NAMES = {"position": ("target_x", "target_y"), "delta": ("dx", "dy")}

OBS_TYPES = (
    "pixels",
    "pixels_agent_pos",
    "environment_state_agent_pos",
    "pixels_environment_state_agent_pos",
)

# Generous finite bounds, as in ModoPushTEnv, keep gymnasium's check_env free of warnings.
_STATE_BOUND = 100.0


def _parts(obs_type: str) -> tuple[bool, bool, bool]:
    """Return whether ``obs_type`` has pixels, agent_pos and environment_state."""
    if obs_type not in OBS_TYPES:
        raise ValueError(f"Unsupported obs_type={obs_type!r}. Expected one of {OBS_TYPES}.")
    return obs_type.startswith("pixels"), obs_type.endswith("agent_pos"), "environment_state" in obs_type


def lerobot_features(
    obs_type: str = "pixels_agent_pos",
    observation_width: int = IMAGE_SIZE,
    observation_height: int = IMAGE_SIZE,
) -> dict[str, tuple[int, ...]]:
    """Shapes of the observations (with LeRobot keys) and of the action, as LeRobot's ``features``."""
    pixels, agent_pos, env_state = _parts(obs_type)
    features: dict[str, tuple[int, ...]] = {}
    if pixels:
        features["observation.image"] = (int(observation_height), int(observation_width), 3)
    if agent_pos:
        features["observation.state"] = (len(STATE_NAMES),)
    if env_state:
        features["observation.environment_state"] = (len(ENV_STATE_NAMES),)
    features["action"] = (2,)
    return features


def sim_settings(task: str = TASK, **kwargs: Any) -> dict[str, Any]:
    """LeRobot ``sim_settings``: fps, control mode, conventions, names, robot type and feature shapes.

    ``kwargs`` are the env options (``obs_type``, ``action_mode``, ``observation_width``, ...),
    given directly or, as LeRobot's integrations pass them, under ``gym_kwargs``.
    """
    options = {**kwargs.get("gym_kwargs", {}), **{k: v for k, v in kwargs.items() if k != "gym_kwargs"}}
    action_mode = options.get("action_mode", "position")
    if action_mode not in ACTION_NAMES:
        raise ValueError(f"Unsupported action_mode={action_mode!r}. Expected 'position' or 'delta'.")
    return {
        "fps": FPS,
        "control_mode": action_mode,
        "semantics": f"modo-{action_mode}-v1",
        "state_names": STATE_NAMES,
        "action_names": ACTION_NAMES[action_mode],
        "robot_type": ROBOT_TYPE,
        "features": lerobot_features(
            options.get("obs_type", "pixels_agent_pos"),
            options.get("observation_width", IMAGE_SIZE),
            options.get("observation_height", IMAGE_SIZE),
        ),
    }


class ModoPushTLeRobotEnv(gym.Env):
    """``ModoPushTEnv`` with LeRobot's observation keys, ``task_description`` and ``info["metrics"]``.

    Args:
        obs_type: one of ``OBS_TYPES``. Types without ``pixels`` skip rendering.
        action_mode: ``"position"`` (default; the exported dataset's ``action``) or
            ``"delta"`` (its ``action_delta``).
        render_mode: ``"rgb_array"`` or ``None``.
        observation_width, observation_height: camera resolution.
        success_coverage: target coverage that counts as success (0.95, as in ``ModoPushT-v0``).
        max_episode_steps: steps before an episode is truncated (300, as in ``ModoPushT-v0``).
        task_description: the language instruction a language-conditioned policy receives.
        **env_kwargs: passed to ``ModoPushTEnv`` (e.g. ``goal_bonus``, ``render_backend``).
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": FPS}

    def __init__(
        self,
        obs_type: str = "pixels_agent_pos",
        action_mode: str = "position",
        render_mode: str | None = "rgb_array",
        observation_width: int = IMAGE_SIZE,
        observation_height: int = IMAGE_SIZE,
        success_coverage: float = 0.95,
        max_episode_steps: int = EPISODE_LENGTH,
        task_description: str = TASK_DESCRIPTION,
        **env_kwargs: Any,
    ) -> None:
        super().__init__()
        self.obs_type = obs_type
        self._pixels, self._agent_pos, self._env_state = _parts(obs_type)
        self.render_mode = render_mode
        self.task = TASK
        self.task_description = task_description
        # Read by LeRobot (through wrappers) as the episode limit; the env also truncates there itself.
        self._max_episode_steps = int(max_episode_steps)
        self._elapsed_steps = 0
        self._env = ModoPushTEnv(
            render_mode=render_mode,
            obs_mode="rgb_state" if self._pixels else "state",
            width=observation_width,
            height=observation_height,
            success_coverage=success_coverage,
            action_mode=action_mode,
            **env_kwargs,
        )
        self.action_mode = action_mode

        obs_spaces: dict[str, spaces.Space] = {}
        if self._pixels:
            obs_spaces["pixels"] = self._env.observation_space["rgb"]
        if self._agent_pos:
            obs_spaces["agent_pos"] = spaces.Box(-_STATE_BOUND, _STATE_BOUND, (len(STATE_NAMES),), np.float32)
        if self._env_state:
            obs_spaces["environment_state"] = spaces.Box(
                -_STATE_BOUND, _STATE_BOUND, (len(ENV_STATE_NAMES),), np.float32
            )
        self.observation_space = spaces.Dict(obs_spaces)
        self.action_space = self._env.action_space

    @property
    def unwrapped_modo(self) -> ModoPushTEnv:
        """The underlying ``ModoPushTEnv`` (physics backend, renderer, poses)."""
        return self._env

    def _convert(self, obs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        if self._pixels:
            out["pixels"] = obs["rgb"]
        if self._agent_pos:
            out["agent_pos"] = obs["state"][:2].astype(np.float32, copy=True)
        if self._env_state:
            out["environment_state"] = obs["state"].astype(np.float32, copy=True)
        return out

    @staticmethod
    def _info(info: dict[str, Any]) -> dict[str, Any]:
        coverage, iou = float(info["coverage"]), float(info["iou"])
        return {
            "is_success": bool(info["is_success"]),
            "coverage": coverage,
            "iou": iou,
            "pos_distance": float(info["pos_distance"]),
            "angle_error": float(info["angle_error"]),
            # Reported per episode by lerobot-eval (taken at the step the episode ended).
            "metrics": {"coverage": coverage, "iou": iou},
        }

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        self._elapsed_steps = 0
        obs, info = self._env.reset(seed=seed, options=options)
        return self._convert(obs), self._info(info)

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self._env.step(np.asarray(action, dtype=np.float32))
        self._elapsed_steps += 1
        truncated = bool(truncated) or self._elapsed_steps >= self._max_episode_steps
        return self._convert(obs), float(reward), bool(terminated), bool(truncated), self._info(info)

    def render(self) -> np.ndarray | None:
        return self._env.render()

    def close(self) -> None:
        self._env.close()

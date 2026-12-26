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

FPS_BY_TASK = {"ModoPickPlace-v1": 25}   # pick-and-place: 40 substeps of 1 ms per step
GOAL_NAMES = ("target_x", "target_y", "target_yaw")
PICK_STATE_NAMES = ("hand_x", "hand_y", "hand_z", "finger_opening")
PICK_ENV_STATE_NAMES = ("hand_x", "hand_y", "hand_z", "finger_opening", "cube_x", "cube_y", "cube_z",
                        "cube_qw", "cube_qx", "cube_qy", "cube_qz", "target_x", "target_y")
PICK_ACTION_NAMES = {"delta": ("dx", "dy", "dz", "grip")}

# Every registered Modo task the wrapper knows (issue #131). Push tasks share Push-T's keys; the random-goal task
# appends the target pose to environment_state; pick-and-place has its own state and a 4-D delta action.
TASK_SPECS: dict[str, dict[str, Any]] = {
    "ModoPushT-v0": {"kind": "push", "description": "Push the T-shaped block into the target zone."},
    "ModoPushL-v0": {"kind": "push", "description": "Push the L-shaped block into the target zone."},
    "ModoPushTPosts-v0": {"kind": "push", "description": "Push the T-shaped block into the target zone, around the posts."},
    "ModoPushU-v0": {"kind": "push", "description": "Push the U-shaped block into the target zone."},
    "ModoPushTContact-v0": {"kind": "push", "description": "Push the T-shaped block into the target zone."},
    "ModoPushTGoal-v0": {"kind": "goal", "description": "Push the T-shaped block to the target pose shown."},
    "ModoPickPlace-v1": {"kind": "pick", "description": "Pick up the cube and place it on the target."},
}


def task_names(task: str) -> dict[str, Any]:
    """State, environment-state and action names of a task."""
    if task not in TASK_SPECS:
        raise ValueError(f"Unknown Modo task {task!r}; available: {sorted(TASK_SPECS)}")
    kind = TASK_SPECS[task]["kind"]
    if kind == "pick":
        return {"state": PICK_STATE_NAMES, "env_state": PICK_ENV_STATE_NAMES, "action": PICK_ACTION_NAMES}
    env_state = ENV_STATE_NAMES + GOAL_NAMES if kind == "goal" else ENV_STATE_NAMES
    return {"state": STATE_NAMES, "env_state": env_state, "action": ACTION_NAMES}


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
    task: str = TASK,
) -> dict[str, tuple[int, ...]]:
    """Shapes of the observations (with LeRobot keys) and of the action, as LeRobot's ``features``."""
    pixels, agent_pos, env_state = _parts(obs_type)
    names = task_names(task)
    features: dict[str, tuple[int, ...]] = {}
    if pixels:
        features["observation.image"] = (int(observation_height), int(observation_width), 3)
    if agent_pos:
        features["observation.state"] = (len(names["state"]),)
    if env_state:
        features["observation.environment_state"] = (len(names["env_state"]),)
    features["action"] = (len(next(iter(names["action"].values()))),)
    return features


def sim_settings(task: str = TASK, **kwargs: Any) -> dict[str, Any]:
    """LeRobot ``sim_settings``: fps, control mode, conventions, names, robot type and feature shapes.

    ``kwargs`` are the env options (``obs_type``, ``action_mode``, ``observation_width``, ...),
    given directly or, as LeRobot's integrations pass them, under ``gym_kwargs``.
    """
    options = {**kwargs.get("gym_kwargs", {}), **{k: v for k, v in kwargs.items() if k != "gym_kwargs"}}
    names = task_names(task)
    default_mode = "delta" if TASK_SPECS[task]["kind"] == "pick" else "position"
    action_mode = options.get("action_mode", default_mode)
    if action_mode not in names["action"]:
        raise ValueError(f"Unsupported action_mode={action_mode!r} for {task}. Expected one of {sorted(names['action'])}.")
    return {
        "fps": FPS_BY_TASK.get(task, FPS),
        "control_mode": action_mode,
        "semantics": f"modo-{action_mode}-v1",
        "state_names": names["state"],
        "action_names": names["action"][action_mode],
        "robot_type": ROBOT_TYPE,
        "features": lerobot_features(
            options.get("obs_type", "pixels_agent_pos"),
            options.get("observation_width", IMAGE_SIZE),
            options.get("observation_height", IMAGE_SIZE),
            task,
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
        task_description: str | None = None,
        task: str = TASK,
        **env_kwargs: Any,
    ) -> None:
        super().__init__()
        self.obs_type = obs_type
        self._pixels, self._agent_pos, self._env_state = _parts(obs_type)
        self.render_mode = render_mode
        names = task_names(task)
        self._kind = TASK_SPECS[task]["kind"]
        self.task = task
        self.task_description = task_description if task_description is not None else TASK_SPECS[task]["description"]
        self._names = names
        self._goal: np.ndarray | None = None
        # Read by LeRobot (through wrappers) as the episode limit; the env also truncates there itself.
        self._max_episode_steps = int(max_episode_steps)
        self._elapsed_steps = 0
        obs_mode = "rgb_state" if self._pixels else "state"
        if self._kind == "pick":
            from modo_sim.env.pick_place import ModoPickPlaceEnv

            if action_mode == "position":   # the default for push tasks; pick-and-place has delta actions only
                action_mode = "delta"
            if action_mode != "delta":
                raise ValueError(f"{task} supports action_mode='delta' only, got {action_mode!r}")
            self._env = ModoPickPlaceEnv(render_mode=render_mode, obs_mode=obs_mode, width=observation_width,
                                         height=observation_height, **env_kwargs)
        else:
            if self._kind == "goal":
                from modo_sim.env.goal_env import ModoPushTGoalEnv as env_cls
            else:
                env_cls = ModoPushTEnv
                if task != TASK:
                    from modo_sim.env import scene_path

                    env_kwargs = {"xml_path": scene_path(task), **env_kwargs}
            self._env = env_cls(
                render_mode=render_mode,
                obs_mode=obs_mode,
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
            obs_spaces["agent_pos"] = spaces.Box(-_STATE_BOUND, _STATE_BOUND, (len(names["state"]),), np.float32)
        if self._env_state:
            obs_spaces["environment_state"] = spaces.Box(
                -_STATE_BOUND, _STATE_BOUND, (len(names["env_state"]),), np.float32
            )
        self.observation_space = spaces.Dict(obs_spaces)
        self.action_space = self._env.action_space

    @property
    def unwrapped_modo(self) -> Any:
        """The underlying ``ModoPushTEnv`` (physics backend, renderer, poses)."""
        return self._env

    def _convert(self, obs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        if self._pixels:
            out["pixels"] = obs["rgb"]
        if self._agent_pos:
            out["agent_pos"] = obs["state"][: len(self._names["state"])].astype(np.float32, copy=True)
        if self._env_state:
            env_state = obs["state"].astype(np.float32, copy=True)
            if self._goal is not None:
                env_state = np.concatenate([env_state, self._goal])
            out["environment_state"] = env_state
        return out

    def _info(self, info: dict[str, Any]) -> dict[str, Any]:
        if self._kind == "pick":
            metrics = {k: float(info[k]) for k in ("cube_to_target", "lifted") if k in info}
            return {"is_success": bool(info["is_success"]), **metrics, "metrics": dict(metrics)}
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
        if self._kind == "goal":   # the target pose drawn at reset joins environment_state for the episode
            xy, yaw = self._env.backend.get_target_pose()
            self._goal = np.array([xy[0], xy[1], yaw], dtype=np.float32)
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

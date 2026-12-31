# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Gymnasium-compliant Push-T environment with swappable visual backends."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, cast

import gymnasium as gym
import mujoco
from gymnasium import spaces
import numpy as np

from modo_sim.physics.mujoco_backend import MujocoBackend, PoseDict
from modo_sim.render.gs_renderer import BaseRenderer, create_renderer


class ModoEnv(gym.Env):
    """Base Gymnasium interface for Modo neuro-physical simulation tasks."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}


class ModoPushTEnv(ModoEnv):
    """CPU-runnable MuJoCo tabletop Push-T manipulation environment.

    Observation space:
      - ``obs_mode="rgb_state"`` (default):
          ``Dict({"rgb": Box(0, 255, (128, 128, 3), uint8), "state": Box(-inf, inf, (11,), float32)})``
      - ``obs_mode="state"`` (headless state-only benchmarking):
          ``Dict({"state": Box(-inf, inf, (11,), float32)})``
      - ``obs_mode="rgb_gs"`` [EXPERIMENTAL], with ``gs_scene="scene.ply"``: as ``rgb_state``, but ``rgb`` is
          rendered from that fitted 3D Gaussian Splatting scene (``modo_sim.render.gs_renderer``, needs PyTorch).
          Default rendering is unchanged.

    Action space:
      - ``Box(-1.0, 1.0, (2,), float32)``.
        ``action_mode="delta"`` (default): pusher target = current position + action * 0.02 m.
        ``action_mode="position"``: absolute pusher target, ``[-1, 1]`` spans the workspace.

    ``info`` always contains ``is_success``, ``coverage`` and ``iou`` (LeRobot-compatible).

    Image options (off by default, the frames are then unchanged):
      - ``occluders=N``: N grey rectangles drawn over every ``rgb`` frame, each side a fraction ``occluder_size``
        (default 0.1 to 0.25) of the image. They are placed per episode from the reset seed and stay fixed for
        the episode. States and physics do not change.
      - ``camera_shift=d``, ``camera_yaw=deg``: per episode the camera moves up to ``d`` metres in the table plane
        and turns up to ``deg`` degrees about its axis, from the reset seed (``info["camera_offset"]``). States
        and physics do not change.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        render_mode: str | None = None,
        render_backend: Literal["mujoco", "3dgs"] = "mujoco",
        obs_mode: Literal["rgb_state", "state", "rgb_gs"] = "rgb_state",
        width: int = 128,
        height: int = 128,
        camera_name: str = "top_cam",
        n_substeps: int = 10,
        success_coverage: float = 0.95,
        action_mode: Literal["delta", "position"] = "delta",
        goal_bonus: float = 10.0,
        xml_path: str | Path | None = None,
        renderer: BaseRenderer | None = None,
        renderer_kwargs: dict[str, Any] | None = None,
        reset_mode: Literal["default", "wide"] = "default",
        occluders: int = 0,
        occluder_size: tuple[float, float] = (0.1, 0.25),
        camera_shift: float = 0.0,
        camera_yaw: float = 0.0,
        mass_range: tuple[float, float] | None = None,
        friction_range: tuple[float, float] | None = None,
        action_repeat: int = 1,
        action_delay: int = 0,
        action_drop: float = 0.0,
        actuator: dict | None = None,
        gs_scene: str | Path | None = None,
    ) -> None:
        super().__init__()
        # issue #464: an actuator model (modo_sim.real.actuator.ActuatorModel.to_dict(), at the control rate) between
        # the commanded and the achieved pusher motion: gain, delay, first-order lag and noise. None: as before.
        self.actuator_model = None
        if actuator is not None:
            from modo_sim.real.actuator import ActuatorModel

            self.actuator_model = ActuatorModel.from_dict(actuator)
        self._actuator: Any = None
        self._target: np.ndarray | None = None
        # issue #463: the action applied at a step is the one sent action_delay steps earlier (before that, the
        # pusher holds still), and each sent action is lost with probability action_drop (position mode keeps the
        # current target; delta mode applies no motion that step). Both default to the environment as before.
        if int(action_delay) < 0:
            raise ValueError(f"action_delay must be >= 0, got {action_delay}")
        if not 0.0 <= float(action_drop) < 1.0:
            raise ValueError(f"action_drop must be in [0, 1), got {action_drop}")
        self.action_delay = int(action_delay)
        self.action_drop = float(action_drop)
        self._pending: list[np.ndarray | None] = []
        self._last_applied: np.ndarray | None = None
        # issue #491: one env step applies the action for action_repeat control steps of n_substeps physics steps
        # each (the physics timestep is unchanged), so a policy acts at 1 / action_repeat of the default rate.
        if int(action_repeat) < 1:
            raise ValueError(f"action_repeat must be >= 1, got {action_repeat}")
        self.action_repeat = int(action_repeat)
        for nm, rng_ in (("mass_range", mass_range), ("friction_range", friction_range)):
            if rng_ is not None and not (len(rng_) == 2 and 0 < float(rng_[0]) <= float(rng_[1])):
                raise ValueError(f"{nm} must be (lo, hi) with 0 < lo <= hi, got {rng_!r}")
        if camera_shift < 0 or camera_yaw < 0:
            raise ValueError(f"camera_shift and camera_yaw must be >= 0, got {camera_shift}, {camera_yaw}")
        if int(occluders) < 0:
            raise ValueError(f"occluders must be >= 0, got {occluders}")
        if not 0 < occluder_size[0] <= occluder_size[1] <= 1:
            raise ValueError(f"occluder_size must be (lo, hi) with 0 < lo <= hi <= 1, got {occluder_size!r}")
        if reset_mode not in ("default", "wide"):
            raise ValueError(f"Unsupported reset_mode={reset_mode!r}. Expected 'default' or 'wide'.")

        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Unsupported render_mode={render_mode!r}. Supported modes: {self.metadata['render_modes']}."
            )
        if obs_mode not in ("rgb_state", "state", "rgb_gs"):
            raise ValueError(f"Unsupported obs_mode={obs_mode!r}. Expected 'rgb_state', 'state' or 'rgb_gs'.")
        if obs_mode == "rgb_gs":   # [EXPERIMENTAL] frames from a fitted 3DGS scene (issue #163)
            if gs_scene is None:
                raise ValueError("obs_mode='rgb_gs' needs gs_scene: the path of a fitted 3DGS scene (.ply), e.g. from "
                                 "scripts/make_gs_scene.py or scripts/fit_gs_scene.py")
            if not Path(gs_scene).is_file():
                raise FileNotFoundError(f"gs_scene {gs_scene!s} does not exist")
            if renderer is not None or render_backend != "mujoco":
                raise ValueError("obs_mode='rgb_gs' chooses its own renderer; leave renderer and render_backend unset")
            try:
                import torch  # noqa: F401
            except ImportError as e:
                raise ImportError("obs_mode='rgb_gs' renders with PyTorch: pip install \"modo-sim[train]\" "
                                  "(or pip install torch)") from e
            render_backend = "3dgs"
            renderer_kwargs = {**(renderer_kwargs or {}), "scene_path": str(gs_scene)}

        self.render_mode = render_mode
        self.render_backend = render_backend
        self.obs_mode = obs_mode
        self.width = int(width)
        self.height = int(height)
        self.camera_name = camera_name
        self.n_substeps = int(n_substeps)
        if not 0.0 < success_coverage <= 1.0:
            raise ValueError(f"success_coverage must be in (0, 1], got {success_coverage}.")
        self.success_coverage = float(success_coverage)
        self.goal_bonus = float(goal_bonus)
        if action_mode not in ("delta", "position"):
            raise ValueError(f"Unsupported action_mode={action_mode!r}. Expected 'delta' or 'position'.")
        self.action_mode = action_mode

        self.backend = MujocoBackend(
            xml_path=xml_path,
            default_width=self.width,
            default_height=self.height,
        )
        # "wide": opt-in out-of-distribution start states (block far from the target, pusher far from the block).
        self.reset_mode = reset_mode
        self.backend.reset_mode = reset_mode
        # Optional random occluders on image observations (issue #128): ``occluders`` grey rectangles, each side a
        # fraction ``occluder_size`` of the image, placed per episode from the reset seed and fixed for the episode.
        # States, physics and the default frames are unchanged.
        self.occluders = int(occluders)
        self.occluder_size = (float(occluder_size[0]), float(occluder_size[1]))
        self._occ_boxes: list[tuple[int, int, int, int, int]] = []
        # Optional camera viewpoint shift (issue #129): per episode, the camera moves up to ``camera_shift`` metres
        # in the table plane and turns up to ``camera_yaw`` degrees about its axis, drawn from the reset seed.
        # Only rendering uses the camera, so states and physics are unchanged.
        self.camera_shift, self.camera_yaw = float(camera_shift), float(camera_yaw)
        self._camera_offset: dict[str, float] | None = None
        if self.camera_shift or self.camera_yaw:
            m = self.backend.model
            self._cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, self.camera_name)
            if self._cam_id < 0:
                raise ValueError(f"camera {self.camera_name!r} not in the scene")
            self._cam_nominal = (m.cam_pos[self._cam_id].copy(), m.cam_quat[self._cam_id].copy())
        # Domain randomisation (issue #155): opt-in per-episode scale factors for the block's mass
        # (mass and inertia) and its friction with the table (joint friction loss and damping), drawn from a
        # generator seeded by the episode's backend seed. Off by default: no draw, the model keeps its values.
        self.mass_range = None if mass_range is None else (float(mass_range[0]), float(mass_range[1]))
        self.friction_range = None if friction_range is None else (float(friction_range[0]), float(friction_range[1]))
        self._domain: dict[str, float] | None = None
        if self.mass_range or self.friction_range:
            m = self.backend.model
            self._t_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "t_block")
            self._t_dofs = [int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)])
                            for j in ("t_x", "t_y", "t_yaw")]
            self._nominal = {"mass": float(m.body_mass[self._t_body]), "inertia": m.body_inertia[self._t_body].copy(),
                             "frictionloss": m.dof_frictionloss[self._t_dofs].copy(),
                             "damping": m.dof_damping[self._t_dofs].copy()}
        self.renderer: BaseRenderer = renderer or create_renderer(
            render_backend=self.render_backend,
            backend=self.backend,
            **(renderer_kwargs or {}),
        )
        if renderer is not None and hasattr(renderer, "bind_backend"):
            renderer.bind_backend(self.backend)  # a 3DGS renderer needs the camera and, without a .ply, the scene

        # State layout (11D):
        # [pusher_x, pusher_y, pusher_vx, pusher_vy, t_x, t_y, cos(t_yaw), sin(t_yaw), t_vx, t_vy, t_wz]
        # Generous finite physical bounds keep check_env(env.unwrapped) completely warning-free.
        state_space = spaces.Box(low=-100.0, high=100.0, shape=(11,), dtype=np.float32)
        if self.obs_mode in ("rgb_state", "rgb_gs"):
            self.observation_space = spaces.Dict(
                {
                    "rgb": spaces.Box(
                        low=0,
                        high=255,
                        shape=(self.height, self.width, 3),
                        dtype=np.uint8,
                    ),
                    "state": state_space,
                }
            )
        else:
            self.observation_space = spaces.Dict({"state": state_space})

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        self._step_count = 0
        self._last_rgb: np.ndarray | None = None

    def get_object_poses(self) -> PoseDict:
        """Return world-frame SE(3) poses for ``pusher`` and ``t_block``."""
        return self.backend.get_object_poses()

    def _build_state_vector(self) -> np.ndarray:
        proprio = self.backend.get_proprio_state()
        t_xy, t_yaw, t_vel = self.backend.get_t_block_state()
        return np.concatenate(
            [
                proprio,
                t_xy,
                np.array([np.cos(t_yaw), np.sin(t_yaw)], dtype=np.float32),
                t_vel,
            ]
        ).astype(np.float32, copy=False)

    def _get_obs(self) -> dict[str, np.ndarray]:
        state = self._build_state_vector()
        if self.obs_mode == "state":
            return {"state": state}

        poses = self.backend.get_object_poses()
        rgb = self.renderer.render(
            poses=poses,
            width=self.width,
            height=self.height,
            camera=self.camera_name,
        )
        if self._occ_boxes:
            rgb = rgb.copy()
            for y0, y1, x0, x1, grey in self._occ_boxes:
                rgb[y0:y1, x0:x1] = grey
        self._last_rgb = rgb
        return {"rgb": rgb, "state": state}

    def _shift_camera(self, rng: np.random.Generator) -> None:
        """Move and turn the camera for this episode, starting from its nominal pose."""
        pos0, quat0 = self._cam_nominal
        r = self.camera_shift * np.sqrt(rng.uniform())
        phi = rng.uniform(-np.pi, np.pi)
        yaw = np.radians(rng.uniform(-self.camera_yaw, self.camera_yaw)) if self.camera_yaw else 0.0
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]), quat0)
        m = self.backend.model
        m.cam_pos[self._cam_id] = pos0 + np.array([r * np.cos(phi), r * np.sin(phi), 0.0])
        m.cam_quat[self._cam_id] = q
        self._camera_offset = {"dx": float(r * np.cos(phi)), "dy": float(r * np.sin(phi)), "yaw_deg": float(np.degrees(yaw))}

    def _draw_occluders(self, rng: np.random.Generator) -> list[tuple[int, int, int, int, int]]:
        """Rectangles (y0, y1, x0, x1, grey level) for this episode."""
        boxes = []
        for _ in range(self.occluders):
            h = max(1, int(round(rng.uniform(*self.occluder_size) * self.height)))
            w = max(1, int(round(rng.uniform(*self.occluder_size) * self.width)))
            y0 = int(rng.integers(0, self.height - h + 1))
            x0 = int(rng.integers(0, self.width - w + 1))
            boxes.append((y0, y0 + h, x0, x0 + w, int(rng.integers(40, 200))))
        return boxes

    def _compute_metrics_and_reward(self) -> tuple[float, bool, dict[str, Any]]:
        t_xy, t_yaw, _ = self.backend.get_t_block_state()
        target_xy, target_yaw = self.backend.get_target_pose()

        pos_distance = float(np.linalg.norm(t_xy - target_xy))
        angle_error = float(np.arctan2(np.sin(t_yaw - target_yaw), np.cos(t_yaw - target_yaw)))

        # Negative Euclidean distance + smooth orientation alignment bonus in [0, 0.5]
        orientation_bonus = 0.25 * (1.0 + float(np.cos(angle_error)))
        # Success follows the usual Push-T rule: the block covers enough of the target area.
        coverage, iou = self.backend.coverage_metrics()
        is_success = bool(coverage >= self.success_coverage)
        completion_bonus = self.goal_bonus if is_success else 0.0

        reward = float(-pos_distance + orientation_bonus + completion_bonus)
        info: dict[str, Any] = {
            "pos_distance": pos_distance,
            "angle_error": angle_error,
            "orientation_bonus": orientation_bonus,
            "coverage": coverage,
            "iou": iou,
            "is_success": is_success,
            "object_poses": self.backend.get_object_poses(),
        }
        return reward, is_success, info

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Start an episode from the start state set by ``seed``; returns ``(observation, info)``."""
        super().reset(seed=seed)
        self._step_count = 0
        self._last_rgb = None
        self._pending, self._last_applied = [], None     # issue #463: no command in transit at the start
        self._actuator, self._target = None, None          # issue #464: the actuator starts at rest

        # Derive backend seed via Gymnasium's seeded RNG for reproducible episodes.
        backend_seed = int(self.np_random.integers(0, 2**31 - 1))
        if self.mass_range or self.friction_range:
            self._apply_domain(np.random.default_rng([backend_seed, 155]))
        if self.camera_shift or self.camera_yaw:
            self._shift_camera(np.random.default_rng([backend_seed, 129]))
        self.backend.reset(seed=backend_seed)
        # issue #466: options={"start_pose": {t_x, t_y, t_yaw, pusher_x, pusher_y}} starts from that pose instead
        start = (options or {}).get("start_pose")
        if start is not None:
            self.backend.set_start_pose(**{k: float(start[k]) for k in ("t_x", "t_y", "t_yaw", "pusher_x", "pusher_y")})
        if self.occluders:
            self._occ_boxes = self._draw_occluders(np.random.default_rng([backend_seed, 128]))

        obs = self._get_obs()
        _, _, info = self._compute_metrics_and_reward()
        if self._camera_offset is not None:
            info["camera_offset"] = dict(self._camera_offset)
        if self._domain is not None:
            info["domain"] = dict(self._domain)
        return obs, info

    def _apply_domain(self, rng: np.random.Generator) -> None:
        """Draw this episode's scale factors and set them on the MuJoCo model (from the nominal values)."""
        m, nom = self.backend.model, self._nominal
        k_mass = float(rng.uniform(*self.mass_range)) if self.mass_range else 1.0
        k_fric = float(rng.uniform(*self.friction_range)) if self.friction_range else 1.0
        m.body_mass[self._t_body] = nom["mass"] * k_mass
        m.body_inertia[self._t_body] = nom["inertia"] * k_mass
        m.dof_frictionloss[self._t_dofs] = nom["frictionloss"] * k_fric
        m.dof_damping[self._t_dofs] = nom["damping"] * k_fric
        self._domain = {"mass_scale": k_mass, "friction_scale": k_fric, "block_mass": nom["mass"] * k_mass}

    def step(
        self, action: np.ndarray
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Apply one action for one control step; returns ``(observation, reward, terminated, truncated, info)``."""
        act = np.asarray(action, dtype=np.float32)
        if act.shape != self.action_space.shape:
            raise ValueError(f"Expected action shape {self.action_space.shape}, got {act.shape}.")
        box = cast(spaces.Box, self.action_space)
        act = np.clip(act, box.low, box.high)

        if self.action_delay or self.action_drop:
            act = self._delayed(act)
        if self.actuator_model is not None:
            act = self._actuated(act)
        for _ in range(self.action_repeat):
            self.backend.step(act, n_substeps=self.n_substeps, mode=self.action_mode)
        self._step_count += 1

        obs = self._get_obs()
        reward, terminated, info = self._compute_metrics_and_reward()
        truncated = False
        if self._domain is not None:
            info["domain"] = dict(self._domain)
        return obs, reward, terminated, truncated, info

    def _actuated(self, act: np.ndarray) -> np.ndarray:
        """The command after the actuator model (issue #464): the commanded displacement of the pusher target goes
        through gain, delay, lag and noise, and the target moves by the achieved displacement."""
        from modo_sim.real.actuator import Actuator

        if self._actuator is None:
            assert self.actuator_model is not None
            self._actuator = Actuator(self.actuator_model, self.np_random)
            self._target = np.asarray(self.backend.get_proprio_state()[:2], float)
        assert self._target is not None
        limit = float(self.backend.workspace_limit)
        if self.action_mode == "delta":      # the backend moves relative to the pusher: pass the achieved step on
            scale = float(self.backend.action_scale)
            achieved = self._actuator.step(np.asarray(act, float) * scale)
            return np.clip(achieved / scale, -1.0, 1.0).astype(np.float32)
        commanded = np.asarray(act, float) * limit - self._target
        self._target = np.clip(self._target + self._actuator.step(commanded), -limit, limit)
        return (self._target / limit).astype(np.float32)

    def _idle_action(self) -> np.ndarray:
        """What the robot does before any command arrives: hold the pusher where it is."""
        if self.action_mode == "position":
            xy = np.asarray(self.backend.get_proprio_state()[:2], np.float32)
            return np.clip(xy / 0.315, -1.0, 1.0).astype(np.float32)
        return np.zeros(cast(spaces.Box, self.action_space).shape, np.float32)

    def _delayed(self, act: np.ndarray) -> np.ndarray:
        """The action applied now under action_delay and action_drop (issue #463)."""
        dropped = bool(self.action_drop) and self.np_random.random() < self.action_drop
        self._pending.append(None if dropped else np.array(act, np.float32))
        arrived = self._pending.pop(0) if len(self._pending) > self.action_delay else None
        if arrived is None:        # nothing arrives now (still in transit, or lost)
            # position mode keeps the current target; delta mode applies no motion that step, as a real robot would
            last = self._last_applied
            arrived = last if (self.action_mode == "position" and last is not None) else self._idle_action()
        self._last_applied = arrived
        return arrived

    def render(self) -> np.ndarray | None:
        """The current RGB frame when ``render_mode="rgb_array"``, else ``None``."""
        if self.render_mode is None:
            return None
        if self.render_mode == "rgb_array":
            if self._last_rgb is not None:
                return self._last_rgb.copy()
            poses = self.backend.get_object_poses()
            return self.renderer.render(
                poses=poses,
                width=self.width,
                height=self.height,
                camera=self.camera_name,
            )
        return None

    def close(self) -> None:
        """Release the renderer and the physics backend."""
        self.renderer.close()
        self.backend.close()

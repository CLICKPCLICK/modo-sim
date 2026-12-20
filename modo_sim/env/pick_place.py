# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Pick-and-place: lift a cube onto a raised target platform with a two-finger gripper."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

PICK_PLACE_SCENE_PATH = Path(__file__).resolve().parents[1] / "physics" / "assets" / "pick_place.xml"

HAND_STEP = 0.01          # one unit of a position action moves the hand target 1 cm
WORKSPACE_XY = 0.25       # hand stays within +-25 cm of the table centre
HAND_Z = (0.025, 0.25)    # hand height range; at 0.025 the fingertips touch the table
GRIP_OPEN = 0.04          # finger opening per side, metres
CUBE_HALF = 0.02
PAD_HALF, PAD_HEIGHT = 0.04, 0.03
SPAWN_XY = 0.15           # cube and target spawn within +-15 cm
MIN_SEPARATION = 0.12     # cube starts at least 12 cm from the target

# state layout: hand xyz (0:3), finger opening (3), cube xyz (4:7), cube quaternion wxyz (7:11), target xy (11:13)
STATE_DIM = 13


class ModoPickPlaceEnv(gym.Env):
    """Lift the cube onto the green platform.

    Action ``Box(-1, 1, (4,))``: hand target moves ``action[:3] * 1 cm``; ``action[3]`` sets the gripper,
    -1 closed and +1 fully open. The platform is 3 cm tall, so pushing the cube does not solve the task.

    Observation: ``{"state": (13,)}`` and, with ``obs_mode="rgb_state"``, ``{"rgb": (H, W, 3) uint8}``.
    ``info`` has ``is_success``, ``placed`` (cube resting on the platform), ``lifted`` and ``cube_to_target``.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 25}

    def __init__(
        self,
        render_mode: str | None = None,
        obs_mode: Literal["rgb_state", "state"] = "state",
        width: int = 128,
        height: int = 128,
        camera_name: str = "top_cam",
        n_substeps: int = 20,
        xml_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        if obs_mode not in ("rgb_state", "state"):
            raise ValueError(f"Unsupported obs_mode={obs_mode!r}. Expected 'rgb_state' or 'state'.")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render_mode={render_mode!r}.")
        self.render_mode, self.obs_mode = render_mode, obs_mode
        self.width, self.height, self.camera_name = int(width), int(height), camera_name
        self.n_substeps = int(n_substeps)
        self.model = mujoco.MjModel.from_xml_path(str(xml_path or PICK_PLACE_SCENE_PATH))
        self.data = mujoco.MjData(self.model)
        self._renderer: mujoco.Renderer | None = None

        m = self.model
        self._hand_target = m.body("hand_target").mocapid[0]
        self._target = m.body("target").mocapid[0]
        self._cube_q = m.jnt_qposadr[m.joint("cube_joint").id]
        self._cube_v = m.jnt_dofadr[m.joint("cube_joint").id]
        self._hand_q = m.jnt_qposadr[m.joint("hand_joint").id]
        self._finger_q = m.jnt_qposadr[m.joint("finger_left_joint").id]
        self._cube_geom = m.geom("cube_geom").id
        self._finger_geoms = {m.geom("finger_left_geom").id, m.geom("finger_right_geom").id}

        self.action_space = spaces.Box(-1.0, 1.0, (4,), np.float32)
        obs = {"state": spaces.Box(-np.inf, np.inf, (STATE_DIM,), np.float32)}
        if obs_mode == "rgb_state":
            obs["rgb"] = spaces.Box(0, 255, (self.height, self.width, 3), np.uint8)
        self.observation_space = spaces.Dict(obs)

    # ------------------------------------------------------------------ helpers
    def _state(self) -> np.ndarray:
        d = self.data
        return np.concatenate([
            d.qpos[self._hand_q:self._hand_q + 3],
            [d.qpos[self._finger_q]],
            d.qpos[self._cube_q:self._cube_q + 7],
            d.mocap_pos[self._target][:2],
        ]).astype(np.float32)

    def _obs(self) -> dict[str, np.ndarray]:
        obs = {"state": self._state()}
        if self.obs_mode == "rgb_state":
            obs["rgb"] = self._render_rgb()
        return obs

    def _render_rgb(self) -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, self.height, self.width)
        self._renderer.update_scene(self.data, camera=self.camera_name)
        return self._renderer.render().copy()

    def _grasped(self) -> bool:
        touching = set()
        for c in self.data.contact[: self.data.ncon]:
            pair = {c.geom1, c.geom2}
            if self._cube_geom in pair:
                touching |= pair & self._finger_geoms
        return len(touching) == 2

    def _info(self) -> dict[str, Any]:
        s = self._state()
        cube, target = s[4:7], s[11:13]
        dist = float(np.linalg.norm(cube[:2] - target))
        speed = float(np.linalg.norm(self.data.qvel[self._cube_v:self._cube_v + 3]))
        on_pad = dist < PAD_HALF - 0.005 and abs(cube[2] - (PAD_HEIGHT + CUBE_HALF)) < 0.006
        placed = bool(on_pad and speed < 0.05)
        return {
            "is_success": bool(placed and not self._grasped()),
            "placed": placed,
            "lifted": bool(cube[2] > CUBE_HALF + 0.02),
            "grasped": self._grasped(),
            "cube_to_target": dist,
        }

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        d = self.data
        mujoco.mj_resetData(self.model, d)
        rng = self.np_random
        target = rng.uniform(-SPAWN_XY, SPAWN_XY, 2)
        while True:
            cube = rng.uniform(-SPAWN_XY, SPAWN_XY, 2)
            if np.linalg.norm(cube - target) >= MIN_SEPARATION:
                break
        yaw = rng.uniform(-np.pi / 4, np.pi / 4)
        d.mocap_pos[self._target] = [target[0], target[1], PAD_HEIGHT / 2]
        d.qpos[self._cube_q:self._cube_q + 3] = [cube[0], cube[1], CUBE_HALF]
        d.qpos[self._cube_q + 3:self._cube_q + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        hand = np.array([0.0, 0.0, 0.15])
        d.qpos[self._hand_q:self._hand_q + 3] = hand
        d.qpos[self._hand_q + 3:self._hand_q + 7] = [1, 0, 0, 0]
        d.mocap_pos[self._hand_target] = hand
        d.ctrl[0] = GRIP_OPEN
        d.qpos[self._finger_q] = GRIP_OPEN
        mujoco.mj_forward(self.model, d)
        for _ in range(50):  # let everything settle
            mujoco.mj_step(self.model, d)
        return self._obs(), self._info()

    def step(self, action):
        a = np.clip(np.asarray(action, np.float32), -1.0, 1.0)
        d = self.data
        tgt = d.mocap_pos[self._hand_target] + a[:3] * HAND_STEP
        tgt[:2] = np.clip(tgt[:2], -WORKSPACE_XY, WORKSPACE_XY)
        tgt[2] = np.clip(tgt[2], *HAND_Z)
        d.mocap_pos[self._hand_target] = tgt
        d.ctrl[0] = (a[3] + 1.0) / 2.0 * GRIP_OPEN
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, d)
        info = self._info()
        s = self._state()
        reach = np.linalg.norm(s[:3] - s[4:7])
        reward = -float(reach) - 2.0 * info["cube_to_target"] + 0.5 * info["lifted"] + 10.0 * info["is_success"]
        return self._obs(), reward, info["is_success"], False, info

    def render(self):
        return self._render_rgb()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


class PickPlaceExpert:
    """Scripted pick-and-place from the state: reach, descend, close, lift, carry, lower, release.

    ``eps`` replaces that fraction of actions with random ones, as for the Push-T planner family.
    """

    CARRY_Z = 0.12
    GRASP_Z = 0.03

    def __init__(self, eps: float = 0.0, seed: int | None = None) -> None:
        self.eps = float(eps)
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self) -> None:
        self.phase, self.wait = 0, 0

    def _move(self, hand, goal, grip):
        a = np.clip((np.asarray(goal) - hand) / HAND_STEP, -1.0, 1.0)
        return np.append(a, grip).astype(np.float32)

    def __call__(self, state: np.ndarray) -> np.ndarray:
        hand, cube, target = state[:3], state[4:7], state[11:13]
        place_z = PAD_HEIGHT + CUBE_HALF + (self.GRASP_Z - CUBE_HALF) + 0.005
        goals = [
            (np.r_[cube[:2], self.CARRY_Z], 1.0),          # 0 above the cube, open
            (np.r_[cube[:2], self.GRASP_Z], 1.0),          # 1 down around it
            (hand, -1.0),                                   # 2 close
            (np.r_[hand[:2], self.CARRY_Z], -1.0),         # 3 lift
            (np.r_[target, self.CARRY_Z], -1.0),           # 4 carry over the platform
            (np.r_[target, place_z], -1.0),                # 5 lower
            (hand, 1.0),                                    # 6 release
            (np.r_[hand[:2], self.CARRY_Z], 1.0),          # 7 move away
        ]
        if self.phase == 0 and cube[2] > CUBE_HALF + 0.01:
            pass
        goal, grip = goals[min(self.phase, 7)]
        act = self._move(hand, goal, grip)
        if self.phase in (2, 6):
            self.wait += 1
            if self.wait >= 8:
                self.phase, self.wait = self.phase + 1, 0
        elif self.phase < 7 and np.linalg.norm(goal - hand) < (0.004 if self.phase in (1, 5) else 0.01):
            self.phase += 1
        if self.phase in (3, 4, 5) and cube[2] < CUBE_HALF + 0.005 and np.linalg.norm(cube[:2] - hand[:2]) > 0.03:
            self.phase = 0  # dropped it: start again
        if self.eps > 0 and self.rng.random() < self.eps:
            act = self.rng.uniform(-1, 1, 4).astype(np.float32)
        return act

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

GOAL_Z = PAD_HEIGHT + CUBE_HALF  # cube centre height when it rests on the platform
RELEASE_WIDTH = 0.03  # v1 success: fingers at least 3 cm open (a grasp holds them at 1.8-2.6 cm)

# state layout: hand xyz (0:3), finger opening (3), cube xyz (4:7), cube quaternion wxyz (7:11), target xy (11:13)
STATE_DIM = 13


def progress(state: np.ndarray, start_state: np.ndarray) -> float:
    """Continuous score in [0, 1]: the share of the start distance between the cube and its resting place on
    the platform that is gone (1 when placed). Works the same on true and on imagined states."""
    goal = np.r_[state[11:13], GOAL_Z]
    d0 = np.linalg.norm(start_state[4:7] - goal)
    return float(np.clip(1.0 - np.linalg.norm(state[4:7] - goal) / max(d0, 1e-6), 0.0, 1.0))


class ModoPickPlaceEnv(gym.Env):
    """Lift the cube onto the green platform.

    Action ``Box(-1, 1, (4,))``: hand target moves ``action[:3] * 1 cm``; ``action[3]`` sets the gripper,
    -1 closed and +1 fully open. The platform is 3 cm tall, so pushing the cube does not solve the task.

    Observation: ``{"state": (13,)}`` and, with ``obs_mode="rgb_state"``, ``{"rgb": (H, W, 3) uint8}``.
    ``info`` has ``is_success``, ``placed`` (cube resting on the platform), ``lifted``, ``cube_to_target`` and
    ``progress`` (continuous, 0 at the start and 1 when placed; the Fidelity Benchmark score).
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 25}

    def __init__(
        self,
        render_mode: str | None = None,
        obs_mode: Literal["rgb_state", "state"] = "state",
        width: int = 128,
        height: int = 128,
        camera_name: str = "top_cam",
        n_substeps: int = 40,
        xml_path: str | Path | None = None,
        release_width: float | None = RELEASE_WIDTH,
    ) -> None:
        """``release_width``: success also needs the fingers at least this far open (v1, the default).
        ``None`` keeps the v0 rule, where any state without two-finger contact counts as released."""
        super().__init__()
        self.release_width = release_width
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
        # Finite physical bounds (metres; quaternion in [-1, 1]); the rim keeps the cube within +-0.34 m.
        lo = np.array([-0.5, -0.5, -0.1, -0.01, -0.5, -0.5, -0.2, -1, -1, -1, -1, -0.5, -0.5], np.float32)
        hi = np.array([0.5, 0.5, 0.5, 0.05, 0.5, 0.5, 0.5, 1, 1, 1, 1, 0.5, 0.5], np.float32)
        obs: dict[str, spaces.Space] = {"state": spaces.Box(lo, hi, (STATE_DIM,), np.float32)}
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
            "is_success": bool(placed and not self._grasped()
                               and (self.release_width is None or s[3] >= self.release_width)),
            "placed": placed,
            "lifted": bool(cube[2] > CUBE_HALF + 0.02),
            "grasped": self._grasped(),
            "cube_to_target": dist,
            "progress": progress(s, self._start_state),
        }

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Start an episode from the start state set by ``seed``; returns ``(observation, info)``."""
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
        self._start_state = self._state()
        return self._obs(), self._info()

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Apply one action for one control step; returns ``(observation, reward, terminated, truncated, info)``."""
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

    def render(self) -> np.ndarray | None:
        """The current RGB frame from the overhead camera."""
        return self._render_rgb()

    def close(self) -> None:
        """Release the offscreen renderer, if one was created."""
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
        """Start a new episode: go back to the first phase (reach above the cube)."""
        self.phase, self.wait = 0, 0

    def _move(self, hand: np.ndarray, goal: np.ndarray | list[float], grip: float) -> np.ndarray:
        a = np.clip((np.asarray(goal) - hand) / HAND_STEP, -1.0, 1.0)
        return np.append(a, grip).astype(np.float32)

    def __call__(self, state: np.ndarray) -> np.ndarray:
        """Next action (4,) for the given state vector."""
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


class RandomPlay:
    """Smoothly varying random actions (an Ornstein-Uhlenbeck walk) with occasional gripper flips.

    Used for the random-interaction training data and as the ``random`` policy of the benchmark.
    """

    def __init__(self, seed: int | None = None, theta: float = 0.15, sigma: float = 0.45, attract: float = 0.0) -> None:
        """``attract`` > 0 pulls the walk towards the cube, so random training data touches it often."""
        self.rng = np.random.default_rng(seed)
        self.theta, self.sigma, self.attract = theta, sigma, attract
        self.reset()

    def reset(self) -> None:
        """Start a new episode: clear the policy's memory between episodes."""
        self.a = np.zeros(3, np.float32)
        self.grip = 1.0

    def __call__(self, state: np.ndarray) -> np.ndarray:
        """Next action (4,) for the given state vector."""
        self.a += -self.theta * self.a + self.sigma * self.rng.standard_normal(3)
        hand = state[:3]
        self.a[2] -= 0.15 * (hand[2] - 0.08) / 0.05  # stay near the cube's height most of the time
        if self.attract:
            self.a += self.attract * np.clip((state[4:7] + [0, 0, 0.01] - hand) / 0.05, -1, 1)
        self.a = np.clip(self.a, -1, 1)
        if self.rng.random() < 0.06:
            self.grip = -self.grip
        return np.append(self.a, self.grip).astype(np.float32)


class Hold:
    """Never moves; keeps the gripper open."""

    def reset(self) -> None:
        """Start a new episode: clear the policy's memory between episodes."""
        pass

    def __call__(self, state: np.ndarray) -> np.ndarray:
        """Next action (4,) for the given state vector."""
        return np.array([0, 0, 0, 1], np.float32)


class PushOnly:
    """A pusher, not a picker: lowers the closed gripper behind the cube and shoves it towards the platform.

    It moves the cube a long way but can never lift it, so it scores partial progress and no success.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Start a new episode: clear the policy's memory between episodes."""
        self.phase = 0

    def __call__(self, state: np.ndarray) -> np.ndarray:
        """Next action (4,) for the given state vector."""
        hand, cube, target = state[:3], state[4:7], state[11:13]
        u = target - cube[:2]
        u = u / max(np.linalg.norm(u), 1e-6)
        behind = np.r_[cube[:2] - 0.045 * u, 0.03]
        if self.phase == 0:
            goal = np.r_[behind[:2], 0.10] if np.linalg.norm(hand[:2] - behind[:2]) > 0.01 else behind
            if np.linalg.norm(hand - behind) < 0.006:
                self.phase = 1
        else:
            goal = np.r_[cube[:2] + 0.03 * u, 0.03]
            if np.linalg.norm(hand[:2] - (cube[:2] - 0.045 * u)) > 0.04:
                self.phase = 0  # lost contact: go around again
        a = np.clip((goal - hand) / HAND_STEP, -1, 1)
        return np.append(a, -1.0).astype(np.float32)


class EarlyDrop(PickPlaceExpert):
    """The expert, but it throws: it lets go while still moving, 12 cm up and 5 cm short of the platform centre."""

    def __call__(self, state: np.ndarray) -> np.ndarray:
        """Next action (4,) for the given state vector."""
        if self.phase == 4 and np.linalg.norm(state[11:13] - state[:2]) < 0.05:
            self.phase, self.wait = 6, 0
        return super().__call__(state)


def benchmark_policies() -> dict[str, Any]:
    """The pick-and-place policy pool: the expert family at four noise levels plus four other behaviours."""
    pool: dict[str, Any] = {f"expert_eps{e}": (lambda s, e=e: PickPlaceExpert(e, seed=s)) for e in (0, 0.1, 0.25, 0.5)}
    pool["early_drop"] = lambda s: EarlyDrop(0.0, seed=s)
    pool["push_only"] = lambda s: PushOnly()
    pool["random"] = lambda s: RandomPlay(seed=s)
    pool["hold"] = lambda s: Hold()
    return pool


# ---------------------------------------------------------------------------------------------- failure stages
# Stages of a pick-and-place episode, defined from the 13-number state alone so that the same rule labels
# physics episodes and imagined ones (a world model predicts states, not contacts). An episode's label is the
# furthest stage it reaches. ``benchmarks/validate_pick_place_stages.py`` compares the labels with MuJoCo's
# contacts on scripted-expert episodes.
STAGES = ("none", "reach", "grasp", "lift", "carry", "place", "release")
GRASP_WIDTH = (0.012, RELEASE_WIDTH)  # finger opening while holding the 4 cm cube (1.8-2.6 cm seen)


def stage_of(state: np.ndarray) -> int:
    """Index into ``STAGES`` of the stage one state shows.

    reach: hand within 2 cm of the cube in x and y and less than 3 cm above its centre; grasp: reach with the
    fingers closed on the cube (opening in ``GRASP_WIDTH``); lift: grasp with the cube more than 2 cm above the
    table; carry: lift with the cube over the platform; place: the cube resting on the platform (the success
    rule's position test); release: place with the fingers open at least ``RELEASE_WIDTH``.
    """
    s = np.asarray(state, dtype=np.float64)
    hand, fingers, cube, target = s[:3], s[3], s[4:7], s[11:13]
    to_target = float(np.linalg.norm(cube[:2] - target))
    if to_target < PAD_HALF - 0.005 and abs(cube[2] - GOAL_Z) < 0.006:
        return 6 if fingers >= RELEASE_WIDTH else 5
    near = float(np.linalg.norm(hand[:2] - cube[:2])) < 0.02 and hand[2] - cube[2] < 0.03
    if not near:
        return 0
    if not (GRASP_WIDTH[0] <= fingers < GRASP_WIDTH[1]):
        return 1
    if cube[2] <= CUBE_HALF + 0.02:
        return 2
    return 4 if to_target < PAD_HALF else 3


def furthest_stage(states: np.ndarray) -> int:
    """The furthest stage over a sequence of states (index into ``STAGES``)."""
    return max((stage_of(s) for s in states), default=0)

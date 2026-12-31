# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""ModoArmReach-v0 [EXPERIMENTAL]: move the SO-ARM100's tip to a random target, with joint position control.

An articulated-arm task for students who want to work with a real robot model (issue #61). The arm is the Standard
Open Arm-100 by The Robot Studio, from MuJoCo Menagerie (Apache-2.0, see ``modo_sim/physics/assets/so_arm100/``),
in the scaled, gravity-compensated form of ``ModoArmPushT-v0``'s scene. The scene is built at load time from
``arm_push_t.xml`` with the Push-T block, target and pusher removed and a target marker added; no new robot files
are added to the repository. Not a benchmark task: it changes no existing task or track.

* Action (5,): changes of the five joint position targets (rotation, pitch, elbow, wrist pitch, wrist roll) in
  [-1, 1]; 1.0 moves a target by ``JOINT_STEP`` rad per 20 ms step. The arm's position servos follow the targets.
* Observation: a dict, as in the other Modo tasks. ``state`` (16,): joint positions (5), joint velocities (5), tip
  position (3), target position (3), metres. ``obs_mode="rgb_state"`` adds ``rgb``, the (128, 128, 3) uint8
  top-camera frame; ``obs_mode="state"`` (the default here, so no renderer is needed) leaves it out.
* Target: drawn per seed by putting the arm in a random joint configuration and taking its tip position (kept
  ``MIN_HEIGHT`` above the table), so every target is reachable.
* Reward: minus the tip-to-target distance (metres). Success, and termination: distance below ``SUCCESS_RADIUS``.

``ArmReachExpert`` is a scripted controller: damped least-squares inverse kinematics on the tip position, then a
joint-target step towards the solution, limited by the action range.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import mujoco
import numpy as np

from modo_sim.physics.mujoco_backend import ARM_PUSH_T_SCENE_PATH

JOINTS = ("arm_Rotation", "arm_Pitch", "arm_Elbow", "arm_Wrist_Pitch", "arm_Wrist_Roll")
HOME = np.array([0.0, -1.2, 1.4, 1.2, 0.0])
JOINT_STEP = 0.05          # rad per step for an action of 1.0
SUCCESS_RADIUS = 0.02      # metres
MIN_HEIGHT = 0.05          # metres above the table for targets
N_SUBSTEPS = 10            # 10 x 2 ms = one 20 ms control step, as in the Push-T tasks
# joint ranges the targets are drawn from: inside the limits and away from poses that fold the arm into the table
TARGET_LO = np.array([-1.2, -1.9, 0.6, -0.6, 0.0])
TARGET_HI = np.array([1.2, -0.6, 2.0, 1.4, 0.0])


def build_model() -> mujoco.MjModel:
    """The reaching scene: the Push-T arm scene without the block, the T target and the pusher, plus a marker."""
    spec = mujoco.MjSpec.from_file(str(ARM_PUSH_T_SCENE_PATH))
    for act in list(spec.actuators):
        if act.name.startswith("act_pusher"):
            spec.delete(act)
    for name in ("target_t", "t_block", "pusher"):
        spec.delete(spec.body(name))
    body = spec.worldbody.add_body(name="reach_target", mocap=True, pos=[0.0, 0.0, 0.1])
    body.add_site(name="reach_target", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[SUCCESS_RADIUS, 0, 0],
                  rgba=[0.2, 0.8, 0.3, 0.5])
    return spec.compile()


class ModoArmReachEnv(gym.Env):
    """Reach a random target with the SO-ARM100's tip; joint position control. [EXPERIMENTAL]"""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, render_mode: str | None = None, width: int = 128, height: int = 128,
                 obs_mode: str = "state") -> None:
        if obs_mode not in ("state", "rgb_state"):
            raise ValueError(f"obs_mode must be 'state' or 'rgb_state', got {obs_mode!r}")
        self.obs_mode = obs_mode
        self.model = build_model()
        self.data = mujoco.MjData(self.model)
        m = self.model
        self._qadr = np.array([m.joint(n).qposadr[0] for n in JOINTS])
        self._dadr = np.array([m.joint(n).dofadr[0] for n in JOINTS])
        self.lo = np.array([m.joint(n).range[0] for n in JOINTS])
        self.hi = np.array([m.joint(n).range[1] for n in JOINTS])
        self._act = np.array([m.actuator(n).id for n in JOINTS])
        self._tip = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "arm_tip")
        self._mocap = int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "reach_target")])
        self._scratch = mujoco.MjData(m)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (5,), np.float32)
        state_space = gym.spaces.Box(-np.inf, np.inf, (16,), np.float32)
        obs: dict[str, gym.spaces.Space] = {"state": state_space} if obs_mode == "state" else \
            {"rgb": gym.spaces.Box(0, 255, (height, width, 3), np.uint8), "state": state_space}
        self.observation_space = gym.spaces.Dict(obs)
        self.render_mode, self._size = render_mode, (width, height)
        self._renderer: mujoco.Renderer | None = None
        self.target = np.zeros(3)

    # ------------------------------------------------------------------------------------------------ helpers
    def tip_of(self, q: np.ndarray) -> np.ndarray:
        """Tip position (3,) for joint angles ``q`` (5,), by forward kinematics on a scratch copy."""
        d = self._scratch
        d.qpos[self._qadr] = q
        mujoco.mj_kinematics(self.model, d)
        return d.site_xpos[self._tip].copy()

    def tip(self) -> np.ndarray:
        """World position (3,) of the arm's tip site."""
        return self.data.site_xpos[self._tip].copy()

    def _state(self) -> np.ndarray:
        d = self.data
        return np.concatenate([d.qpos[self._qadr], d.qvel[self._dadr], self.tip(), self.target]).astype(np.float32)

    def _frame(self) -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=self._size[1], width=self._size[0])
        self._renderer.update_scene(self.data, camera="top_cam")
        return self._renderer.render().copy()

    def _obs(self) -> dict[str, np.ndarray]:
        s = self._state()
        return {"state": s} if self.obs_mode == "state" else {"rgb": self._frame(), "state": s}

    def _info(self) -> dict:
        dist = float(np.linalg.norm(self.tip() - self.target))
        return {"distance": dist, "is_success": dist < SUCCESS_RADIUS}

    # ------------------------------------------------------------------------------------------------ Gymnasium
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Start an episode from the start state set by ``seed``; returns ``(observation, info)``."""
        super().reset(seed=seed)
        rng = self.np_random
        while True:   # a reachable target, above the table
            q_goal = rng.uniform(TARGET_LO, TARGET_HI)
            self.target = self.tip_of(q_goal)
            if self.target[2] > MIN_HEIGHT:
                break
        d = self.data
        mujoco.mj_resetData(self.model, d)
        q0 = np.clip(HOME + rng.uniform(-0.1, 0.1, 5) * np.array([1, 1, 1, 1, 0]), self.lo, self.hi)
        d.qpos[self._qadr] = q0
        d.ctrl[self._act] = q0
        d.mocap_pos[self._mocap] = self.target
        mujoco.mj_forward(self.model, d)
        return self._obs(), self._info()

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Apply one action for one control step; returns ``(observation, reward, terminated, truncated, info)``."""
        a = np.clip(np.asarray(action, np.float64).reshape(5), -1.0, 1.0)
        d = self.data
        d.ctrl[self._act] = np.clip(d.ctrl[self._act] + a * JOINT_STEP, self.lo, self.hi)
        for _ in range(N_SUBSTEPS):
            mujoco.mj_step(self.model, d)
        info = self._info()
        return self._obs(), -info["distance"], bool(info["is_success"]), False, info

    def render(self) -> np.ndarray | None:
        """The current RGB frame when ``render_mode="rgb_array"``, else ``None``."""
        return self._frame() if self.render_mode == "rgb_array" else None

    def close(self) -> None:
        """Release the offscreen renderer, if one was created."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


class ArmReachExpert:
    """Scripted controller: inverse kinematics on the tip position, then a bounded step of the joint targets."""

    def __init__(self, env: ModoArmReachEnv, iterations: int = 30, damping: float = 0.05) -> None:
        self.env, self.iterations, self.damping = env, iterations, damping
        self._jacp = np.zeros((3, env.model.nv))

    def solve(self, q0: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """Joint angles (5,) that put the tip at ``goal``, starting from ``q0`` (wrist roll held)."""
        env, d = self.env, self.env._scratch
        q = q0.copy()
        for _ in range(self.iterations):
            d.qpos[env._qadr] = q
            mujoco.mj_kinematics(env.model, d)
            mujoco.mj_comPos(env.model, d)
            err = goal - d.site_xpos[env._tip]
            mujoco.mj_jacSite(env.model, d, self._jacp, None, env._tip)
            J = self._jacp[:, env._dadr[:4]]
            dq = J.T @ np.linalg.solve(J @ J.T + self.damping ** 2 * np.eye(3), err)
            q[:4] = np.clip(q[:4] + dq, env.lo[:4], env.hi[:4])
        return q

    def __call__(self, obs: dict[str, np.ndarray] | None = None) -> np.ndarray:
        """Next action for the current environment state (the observation argument is not needed)."""
        env = self.env
        ctrl = env.data.ctrl[env._act].copy()
        q_star = self.solve(ctrl, env.target)
        return np.clip((q_star - ctrl) / JOINT_STEP, -1.0, 1.0).astype(np.float32)


__all__ = ["ArmReachExpert", "ModoArmReachEnv", "build_model"]

# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""ModoArmPushT-v0 [EXPERIMENTAL]: Push-T pushed by an SO-ARM100 robot arm.

The scene (``modo_sim/physics/assets/arm_push_t.xml``, built by ``scripts/make_arm_scene.py``) adds the
Standard Open Arm-100 by The Robot Studio (MJCF from MuJoCo Menagerie, Apache-2.0) to the Push-T table, with
its lengths scaled so that its tip reaches the whole table. The action space is Push-T's: a planar delta of
the pusher in [-1, 1]^2, 1.0 = 2 cm per 20 ms step. The environment turns the commanded position into joint
targets with damped least-squares inverse kinematics (tip at a fixed height above the table, gripper pointing
straight down) and the arm's position servos follow them.

The pusher is a tool on a compliant planar mount at the arm's tip: at every physics substep it is pulled
towards the measured tip by Push-T's own pusher drive (800 N/m). The block therefore meets the same light,
compliant pusher as in Push-T, driven by the arm instead of by a direct planar actuator; with a stiff tool the
Push-T expert's plans fail, because they assume that compliance.

Observations, reward and success are those of Push-T (the pusher values are the tool's). ``info`` adds
``tip_error_m`` (commanded target to measured arm tip) and ``tool_offset_m`` (arm tip to tool).
"""

from __future__ import annotations

from typing import Any, cast

from gymnasium import spaces

import mujoco
import numpy as np

from modo_sim.env.base_env import ModoPushTEnv
from modo_sim.physics.mujoco_backend import ARM_PUSH_T_SCENE_PATH, MujocoBackend

IK_JOINTS = ("arm_Rotation", "arm_Pitch", "arm_Elbow", "arm_Wrist_Pitch")
ARM_ACTUATORS = ("arm_Rotation", "arm_Pitch", "arm_Elbow", "arm_Wrist_Pitch", "arm_Wrist_Roll")
TIP_HEIGHT = 0.024                    # metres: centre of the tip cylinder, its bottom 6 mm above the table
DOWN = np.array([0.0, 0.0, -1.0])     # the gripper points straight down
HOME = np.array([0.0, -1.2, 1.4, 1.2])
ORIENT_WEIGHT = 0.03                  # pointing down matters less than the tip position (tuned locally)


class ModoArmPushTEnv(ModoPushTEnv):
    """Push-T with an SO-ARM100 as the pusher; same spaces as ``ModoPushT-v0``. [EXPERIMENTAL]"""

    def __init__(self, ik_iterations: int = 15, ik_damping: float = 0.05, **kwargs: Any) -> None:
        kwargs.setdefault("xml_path", str(ARM_PUSH_T_SCENE_PATH))
        super().__init__(**kwargs)
        m = self.backend.model
        self._ik_iters, self._ik_damp = int(ik_iterations), float(ik_damping)
        self._tip = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "arm_tip")
        self._jaw = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "arm_Fixed_Jaw")
        self._qadr = np.array([m.joint(n).qposadr[0] for n in IK_JOINTS])
        self._dadr = np.array([m.joint(n).dofadr[0] for n in IK_JOINTS])
        self._lo = np.array([m.joint(n).range[0] for n in IK_JOINTS])
        self._hi = np.array([m.joint(n).range[1] for n in IK_JOINTS])
        self._act = np.array([m.actuator(n).id for n in ARM_ACTUATORS])
        self._roll_adr = m.joint("arm_Wrist_Roll").qposadr[0]
        self._scratch = mujoco.MjData(m)
        self._jacp = np.zeros((3, m.nv))
        self._jacr = np.zeros((3, m.nv))

    # ---------------------------------------------------------------------------- kinematics
    def _pointing(self, d: mujoco.MjData) -> np.ndarray:
        """Direction the gripper points in (the fixed jaw's -y axis), world frame."""
        return -d.xmat[self._jaw].reshape(3, 3)[:, 1]

    def solve_ik(self, target_xy: np.ndarray, q0: np.ndarray, iterations: int | None = None) -> np.ndarray:
        """Joint angles (4,) that put the tip at ``(x, y, TIP_HEIGHT)`` pointing down, starting from ``q0``."""
        m, d = self.backend.model, self._scratch
        d.qpos[:] = self.backend.data.qpos
        d.qpos[self._roll_adr] = 0.0
        q = np.clip(np.asarray(q0, float).copy(), self._lo, self._hi)
        goal = np.array([target_xy[0], target_xy[1], TIP_HEIGHT])
        for _ in range(iterations or self._ik_iters):
            d.qpos[self._qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            err_p = goal - d.site_xpos[self._tip]
            err_r = np.cross(self._pointing(d), DOWN)
            mujoco.mj_jacSite(m, d, self._jacp, self._jacr, self._tip)
            J = np.vstack([self._jacp[:, self._dadr], ORIENT_WEIGHT * self._jacr[:, self._dadr]])
            e = np.concatenate([err_p, ORIENT_WEIGHT * err_r])
            dq = J.T @ np.linalg.solve(J @ J.T + self._ik_damp ** 2 * np.eye(6), e)
            q = np.clip(q + dq, self._lo, self._hi)
        return q

    def tip_state(self) -> tuple[np.ndarray, np.ndarray]:
        """Measured tip position (x, y) and velocity (vx, vy), metres and m/s."""
        d = self.backend.data
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(self.backend.model, d, mujoco.mjtObj.mjOBJ_SITE, self._tip, vel, 0)
        return d.site_xpos[self._tip][:2].copy(), vel[3:5].copy()

    # ---------------------------------------------------------------------------- Gymnasium API
    def _tool_xy(self) -> np.ndarray:
        b, d = self.backend, self.backend.data
        return np.array([d.qpos[b._qpos_idx["pusher_x"]], d.qpos[b._qpos_idx["pusher_y"]]])

    def _extra_info(self, info: dict, target: np.ndarray) -> dict:
        tip = self.tip_state()[0]
        info["tip_error_m"] = float(np.linalg.norm(tip - target))
        info["tool_offset_m"] = float(np.linalg.norm(tip - self._tool_xy()))
        return info

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Start an episode from the start state set by ``seed``; returns ``(observation, info)``."""
        super().reset(seed=seed, options=options)
        b, d = self.backend, self.backend.data
        target = self._tool_xy()
        q = self.solve_ik(target, HOME, iterations=60)
        d.qpos[self._qadr] = q
        d.qpos[self._roll_adr] = 0.0
        d.qvel[:] = 0.0
        d.ctrl[self._act] = np.append(q, 0.0)
        mujoco.mj_forward(b.model, d)
        d.ctrl[0], d.ctrl[1] = target
        obs = self._get_obs()
        _, _, info = self._compute_metrics_and_reward()
        return obs, self._extra_info(info, target)

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Apply one action for one control step; returns ``(observation, reward, terminated, truncated, info)``."""
        act = np.asarray(action, dtype=np.float32)
        if act.shape != self.action_space.shape:
            raise ValueError(f"Expected action shape {self.action_space.shape}, got {act.shape}.")
        box = cast(spaces.Box, self.action_space)
        act = np.clip(act, box.low, box.high)
        b, d = self.backend, self.backend.data
        b.apply_action(act, mode=self.action_mode)     # commanded position, from the tool as in Push-T
        target = np.array([d.ctrl[0], d.ctrl[1]])
        q = self.solve_ik(target, d.ctrl[self._act[:4]])
        d.ctrl[self._act] = np.append(q, 0.0)
        for _ in range(int(self.n_substeps)):
            d.ctrl[0], d.ctrl[1] = d.site_xpos[self._tip][:2]   # the tool's mount follows the arm's tip
            mujoco.mj_step(b.model, d)
        self._step_count += 1
        obs = self._get_obs()
        reward, terminated, info = self._compute_metrics_and_reward()
        return obs, reward, terminated, False, self._extra_info(info, target)


class ArmPushTExpert:
    """The Push-T scripted expert driving the arm: it plans on a plain Push-T copy synced to the arm's state.

    ``PushTExpert`` imagines pushes by simulating its backend, which in the arm scene would not move the arm, so
    the expert plans on a separate ``MujocoBackend`` (the Push-T scene) whose pusher and block are copied from
    the arm scene before every action. Its behaviour on the other scenes is unchanged.
    """

    def __init__(self, env: ModoArmPushTEnv) -> None:
        from modo_sim.experts import PushTExpert

        self.env = cast(ModoArmPushTEnv, env.unwrapped if hasattr(env, "unwrapped") else env)
        self.plan = MujocoBackend()
        self.expert = PushTExpert(self.plan)

    def reset(self) -> None:
        """Forget the current plan (call at the start of each episode)."""
        self.expert.reset()

    def _sync(self) -> None:
        src, dst = self.env.backend, self.plan
        sq, sv, q, dv = src._qpos_idx, src._dof_idx, dst._qpos_idx, dst._dof_idx
        for k in ("t_x", "t_y", "t_yaw", "pusher_x", "pusher_y"):
            dst.data.qpos[q[k]] = src.data.qpos[sq[k]]
            dst.data.qvel[dv[k]] = src.data.qvel[sv[k]]
        dst.data.ctrl[0], dst.data.ctrl[1] = dst.data.qpos[q["pusher_x"]], dst.data.qpos[q["pusher_y"]]
        dst.data.mocap_pos[:] = src.data.mocap_pos[: dst.model.nmocap]
        dst.data.mocap_quat[:] = src.data.mocap_quat[: dst.model.nmocap]
        mujoco.mj_forward(dst.model, dst.data)

    def __call__(self, obs: Any = None) -> np.ndarray:
        """Next action for the current environment state (the observation argument is not needed)."""
        self._sync()
        return self.expert()

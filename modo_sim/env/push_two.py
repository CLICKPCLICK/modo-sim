# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""ModoPushTwo-v0 [EXPERIMENTAL]: push two T blocks onto two targets (multi-object contact).

The scene (``modo_sim/physics/assets/push_two.xml``) is Push-T's with a second T block (same shape, mass and
friction, drawn purple) and a second target (drawn orange). The first target sits 13 cm left of the table centre,
the second 13 cm right. The action space, control rate and pusher are Push-T's.

* Reset: the first block and the pusher are drawn as in Push-T; the second block is then drawn from the reset seed
  within 21 cm of the centre, at least 26 cm from the first block and clear of the pusher.
* State (18 values): pusher x, y, vx, vy; block 1 x, y, cos yaw, sin yaw, vx, vy, yaw rate; block 2 the same.
* ``info``: ``coverage1`` and ``coverage2`` (each block on its own target), ``coverage`` (their mean), ``iou``
  (mean), ``is_success`` (both coverages at least ``success_coverage``).
* Reward: the sum of Push-T's distance and orientation terms for both blocks, plus the goal bonus on success.

``PushTwoExpert`` pushes the blocks one after the other: it runs the Push-T scripted expert on a plain Push-T copy
synced to the pusher and the block it is working on, with that block's target.
"""

from __future__ import annotations

from typing import Any, cast

from gymnasium import spaces
import mujoco
import numpy as np

from modo_sim.env.base_env import ModoPushTEnv
from modo_sim.physics.mujoco_backend import PUSH_TWO_SCENE_PATH, MujocoBackend

BLOCK2_RANGE = 0.21       # m: the second block's centre is drawn in [-0.21, 0.21]^2
MIN_BLOCK_GAP = 0.26      # m between the block centres at reset (each T reaches 11 cm from its centre)
STATE_DIM = 18


class ModoPushTwoEnv(ModoPushTEnv):
    """Two T blocks, two targets; success when both are covered. [EXPERIMENTAL]"""

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("xml_path", str(PUSH_TWO_SCENE_PATH))
        super().__init__(**kwargs)
        m = self.backend.model
        self._q2 = {k: int(m.joint(k).qposadr[0]) for k in ("t2_x", "t2_y", "t2_yaw")}
        self._v2 = {k: int(m.joint(k).dofadr[0]) for k in ("t2_x", "t2_y", "t2_yaw")}
        self._target2 = int(m.body_mocapid[m.body("target_t2").id])
        self._block2_geoms = [m.geom(n).id for n in ("t2_bar", "t2_stem")]
        state = spaces.Box(low=-100.0, high=100.0, shape=(STATE_DIM,), dtype=np.float32)
        if self.obs_mode == "rgb_state":
            self.observation_space = spaces.Dict({"rgb": cast(spaces.Dict, self.observation_space)["rgb"], "state": state})
        else:
            self.observation_space = spaces.Dict({"state": state})

    # ------------------------------------------------------------------ second block
    def block2_state(self) -> tuple[np.ndarray, float, np.ndarray]:
        """Second block's ``(xy position (2,), yaw, velocity (vx, vy, yaw rate))``."""
        d = self.backend.data
        xy = np.array([d.qpos[self._q2["t2_x"]], d.qpos[self._q2["t2_y"]]], np.float32)
        vel = np.array([d.qvel[self._v2[k]] for k in ("t2_x", "t2_y", "t2_yaw")], np.float32)
        return xy, float(d.qpos[self._q2["t2_yaw"]]), vel

    def target2_pose(self) -> tuple[np.ndarray, float]:
        """Second target's ``(xy position (2,), yaw)``."""
        d = self.backend.data
        q = d.mocap_quat[self._target2]
        yaw = float(np.arctan2(2.0 * (q[0] * q[3] + q[1] * q[2]), 1.0 - 2.0 * (q[2] ** 2 + q[3] ** 2)))
        return d.mocap_pos[self._target2][:2].astype(np.float32).copy(), yaw

    def coverage2(self) -> tuple[float, float]:
        """``(coverage, iou)`` of the second block on the second target (same grid as Push-T's coverage)."""
        b = self.backend
        g_xy, g_yaw = self.target2_pose()
        t_xy, t_yaw, _ = self.block2_state()
        cg, sg = np.cos(g_yaw), np.sin(g_yaw)
        world = b._coverage_grid @ np.array([[cg, sg], [-sg, cg]]) + g_xy
        ct, st = np.cos(t_yaw), np.sin(t_yaw)
        frac = float(np.mean(b.t_contains((world - t_xy) @ np.array([[ct, -st], [st, ct]]))))
        inter = frac * b.t_area
        return frac, float(inter / max(2.0 * b.t_area - inter, 1e-12))

    # ------------------------------------------------------------------ Gymnasium API
    def _build_state_vector(self) -> np.ndarray:
        xy, yaw, vel = self.block2_state()
        return np.concatenate([super()._build_state_vector(), xy, [np.cos(yaw), np.sin(yaw)], vel]).astype(np.float32)

    def _compute_metrics_and_reward(self) -> tuple[float, bool, dict[str, Any]]:
        r1, _, info = super()._compute_metrics_and_reward()
        r1 -= self.goal_bonus if info["is_success"] else 0.0
        xy, yaw, _ = self.block2_state()
        g_xy, g_yaw = self.target2_pose()
        ang = float(np.arctan2(np.sin(yaw - g_yaw), np.cos(yaw - g_yaw)))
        r2 = -float(np.linalg.norm(xy - g_xy)) + 0.25 * (1.0 + float(np.cos(ang)))
        c1, iou1 = info["coverage"], info["iou"]
        c2, iou2 = self.coverage2()
        success = bool(c1 >= self.success_coverage and c2 >= self.success_coverage)
        info.update(coverage1=c1, coverage2=c2, coverage=0.5 * (c1 + c2), iou=0.5 * (iou1 + iou2),
                    is_success=success, pos_distance2=float(np.linalg.norm(xy - g_xy)), angle_error2=ang)
        return float(r1 + r2 + (self.goal_bonus if success else 0.0)), success, info

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Start an episode from the start state set by ``seed``; returns ``(observation, info)``."""
        super().reset(seed=seed, options=options)
        b, d = self.backend, self.backend.data
        rng = np.random.default_rng(int(self.np_random.integers(0, 2**31 - 1)))
        t1 = np.array([d.qpos[b._qpos_idx["t_x"]], d.qpos[b._qpos_idx["t_y"]]])
        p = np.array([d.qpos[b._qpos_idx["pusher_x"]], d.qpos[b._qpos_idx["pusher_y"]]])
        for _ in range(10_000):
            xy = rng.uniform(-BLOCK2_RANGE, BLOCK2_RANGE, 2)
            if np.linalg.norm(xy - t1) >= MIN_BLOCK_GAP and np.linalg.norm(xy - p) >= b.spawn_clearance:
                break
        yaw = float(rng.uniform(-np.pi, np.pi))
        d.qpos[self._q2["t2_x"]], d.qpos[self._q2["t2_y"]], d.qpos[self._q2["t2_yaw"]] = xy[0], xy[1], yaw
        for k in self._v2.values():
            d.qvel[k] = 0.0
        mujoco.mj_forward(b.model, d)
        obs = self._get_obs()
        _, _, info = self._compute_metrics_and_reward()
        return obs, info


class PushTwoExpert:
    """Scripted expert for ModoPushTwo-v0: the Push-T expert on block 1, then on block 2.

    It plans on a plain Push-T ``MujocoBackend`` whose pusher and block are copied from the block being worked on,
    with that block's target, before every action. It moves to the second block once the first covers its target
    (``env.success_coverage``) and goes back if a later push knocks the first block off. The block it is not
    working on is not in its plan, so pushes that hit it are not foreseen.
    """

    def __init__(self, env: ModoPushTwoEnv) -> None:
        from modo_sim.experts import PushTExpert

        self.env = cast(ModoPushTwoEnv, env.unwrapped if hasattr(env, "unwrapped") else env)
        self.plan = MujocoBackend()
        self.expert = PushTExpert(self.plan)
        self.active: int | None = None

    def reset(self) -> None:
        """Forget the current plan (call at the start of each episode)."""
        self.expert.reset()
        self.active = None

    def _sync(self, block: int) -> None:
        e, src, dst = self.env, self.env.backend, self.plan
        sq, sv, q, v = src._qpos_idx, src._dof_idx, dst._qpos_idx, dst._dof_idx
        for k in ("pusher_x", "pusher_y"):
            dst.data.qpos[q[k]] = src.data.qpos[sq[k]]
            dst.data.qvel[v[k]] = src.data.qvel[sv[k]]
        if block == 0:
            pose = [src.data.qpos[sq[k]] for k in ("t_x", "t_y", "t_yaw")]
            vel = [src.data.qvel[sv[k]] for k in ("t_x", "t_y", "t_yaw")]
            g_pos = src.data.mocap_pos[src._target_mocap_id]
            g_quat = src.data.mocap_quat[src._target_mocap_id]
        else:
            pose = [src.data.qpos[e._q2[k]] for k in ("t2_x", "t2_y", "t2_yaw")]
            vel = [src.data.qvel[e._v2[k]] for k in ("t2_x", "t2_y", "t2_yaw")]
            g_pos, g_quat = src.data.mocap_pos[e._target2], src.data.mocap_quat[e._target2]
        for k, x, w in zip(("t_x", "t_y", "t_yaw"), pose, vel):
            dst.data.qpos[q[k]], dst.data.qvel[v[k]] = x, w
        dst.data.ctrl[0], dst.data.ctrl[1] = src.data.ctrl[0], src.data.ctrl[1]
        dst.data.mocap_pos[dst._target_mocap_id] = g_pos
        dst.data.mocap_quat[dst._target_mocap_id] = g_quat
        mujoco.mj_forward(dst.model, dst.data)

    def __call__(self, obs: Any = None) -> np.ndarray:
        """Next action for the current environment state (the observation argument is not needed)."""
        e = self.env
        c1, _ = e.backend.coverage_metrics()
        c2, _ = e.coverage2()
        block = 0 if c1 < e.success_coverage else (1 if c2 < e.success_coverage else 0)
        if block != self.active:
            self.expert.reset()
            self.active = block
        self._sync(block)
        return self.expert()


__all__ = ["ModoPushTwoEnv", "PushTwoExpert"]

# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""ModoInsert-v0 [EXPERIMENTAL]: planar peg insertion. Push the T block's stem (the peg) into a slot.

The scene (``modo_sim/physics/assets/insert.xml``) is Push-T's with a slot south of the table centre: two fixed
walls 5.2 cm apart (4 mm of clearance on each side of the 4.4 cm stem) from the entrance at y = -10 cm to the south
rail, and a funnel from the entrance to +-10 cm at y = -4 cm. The T's bar is the peg's head and stops on the funnel.
The target drawn on the table is the fully inserted pose.

* Reset (from the seed): the block within 5 cm of the slot's axis, 8 to 15 cm north of the table centre, its stem
  turned at most 0.3 rad from the slot's axis; the pusher 25 to 30 cm north of the centre.
* ``info["insertion_depth"]``: how far the stem's tip is past the entrance along the slot (metres, 0 outside), and
  ``info["is_success"]``: depth at least ``success_depth`` (default 5 cm; the bar stops the stem at about 6 cm). ``coverage`` and
  ``iou`` are measured against the inserted pose as in Push-T.
* State, actions, rendering and reward terms are Push-T's (the reward uses the inserted pose as target).

``InsertExpert`` is a feedback controller that pushes the T down from the top of its bar, off centre to turn it.
"""

from __future__ import annotations

from typing import Any, cast

import mujoco
import numpy as np

from modo_sim.env.base_env import ModoPushTEnv
from modo_sim.physics.mujoco_backend import INSERT_SCENE_PATH

SLOT_X = 0.0
SLOT_ENTRANCE_Y = -0.10
STEM_TIP = np.array([0.0, -0.11])     # block frame: tip of the stem (stem centre -0.044, half length 0.066)
SLOT_HALF_WIDTH = 0.026
BAR_TOP, BAR_HALF, PUSHER_RADIUS = 0.066, 0.09, 0.022   # block frame: top edge and half length of the bar


class ModoInsertEnv(ModoPushTEnv):
    """Push the T's stem into the slot; success at ``success_depth`` metres of insertion. [EXPERIMENTAL]"""

    def __init__(self, success_depth: float = 0.05, **kwargs: Any) -> None:
        kwargs.setdefault("xml_path", str(INSERT_SCENE_PATH))
        super().__init__(**kwargs)
        self.success_depth = float(success_depth)

    def insertion_depth(self) -> float:
        """Metres of the stem's tip past the slot entrance, 0 while the tip is outside the slot's width."""
        xy, yaw, _ = self.backend.get_t_block_state()
        c, s = np.cos(yaw), np.sin(yaw)
        tip = xy + np.array([c * STEM_TIP[0] - s * STEM_TIP[1], s * STEM_TIP[0] + c * STEM_TIP[1]])
        if abs(tip[0] - SLOT_X) > SLOT_HALF_WIDTH:
            return 0.0
        return float(max(0.0, SLOT_ENTRANCE_Y - tip[1]))

    def _compute_metrics_and_reward(self) -> tuple[float, bool, dict[str, Any]]:
        reward, _, info = super()._compute_metrics_and_reward()
        if info["is_success"]:
            reward -= self.goal_bonus
        depth = self.insertion_depth()
        success = depth >= self.success_depth
        info.update(insertion_depth=depth, is_success=success)
        return float(reward + (self.goal_bonus if success else 0.0)), success, info

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Start an episode from the start state set by ``seed``; returns ``(observation, info)``."""
        super().reset(seed=seed, options=options)
        b, d = self.backend, self.backend.data
        rng = np.random.default_rng(int(self.np_random.integers(0, 2**31 - 1)))
        q = b._qpos_idx
        d.qpos[q["t_x"]] = SLOT_X + rng.uniform(-0.05, 0.05)
        d.qpos[q["t_y"]] = rng.uniform(0.08, 0.15)
        d.qpos[q["t_yaw"]] = rng.uniform(-0.3, 0.3)
        px, py = rng.uniform(-0.25, 0.25), rng.uniform(0.25, 0.30)
        d.qpos[q["pusher_x"]], d.qpos[q["pusher_y"]] = px, py
        d.qvel[:] = 0.0
        d.ctrl[0], d.ctrl[1] = px, py
        mujoco.mj_forward(b.model, d)
        obs = self._get_obs()
        _, _, info = self._compute_metrics_and_reward()
        return obs, info


def insert_delta(t: np.ndarray, yaw: float, p: np.ndarray, action_scale: float, k_yaw: float = 0.15,
                 depth: float = 0.02, offset: float | None = None) -> np.ndarray:
    """The insert controller's delta action from the block position ``t``, its yaw and the pusher position ``p``.

    Used by ``InsertExpert`` (reading the simulator) and by the benchmark's ``insertctl`` policy (reading the
    state history), so both act identically on the same state. ``offset`` (metres along the bar) replaces the
    yaw feedback ``k_yaw * yaw`` as the pressing point; the spiral-search policy sets it.
    """
    t = np.asarray(t, np.float64)
    p = np.asarray(p, np.float64)
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    top = BAR_TOP + PUSHER_RADIUS
    along = k_yaw * yaw if offset is None else offset
    contact = t + R @ np.array([float(np.clip(along, -0.06, 0.06)), top])
    pb = R.T @ (p - t)                                    # pusher in the block's frame
    if pb[1] < top - 0.006:                               # below the bar's top edge
        if abs(pb[0]) < BAR_HALF + PUSHER_RADIUS + 0.01:  # under or beside the block: move out sideways
            side = np.copysign(BAR_HALF + PUSHER_RADIUS + 0.03, pb[0] if pb[0] != 0 else 1.0)
            target = t + R @ np.array([side, pb[1]])
        else:                                             # clear of the bar's end: climb past it
            target = t + R @ np.array([pb[0], top + 0.02])
    elif np.linalg.norm(p - contact) > 0.012:             # above the bar: move onto the contact point
        target = contact + R @ np.array([0.0, 0.004])
    else:                                                 # press down towards the slot
        target = contact + np.array([0.0, -depth])
    return np.clip((target - p) / action_scale, -1, 1).astype(np.float32)


class InsertExpert:
    """Scripted expert for ModoInsert-v0: push the T straight down from the top of its bar.

    The pusher goes around the block if it is below the bar's top edge, then presses on the bar's top edge and
    pushes towards the slot. It presses off centre (``k_yaw`` metres per radian of yaw) to turn the stem towards the
    slot's axis; the funnel does the sideways alignment. It reads the block and pusher poses from the simulator.
    """

    def __init__(self, env: ModoInsertEnv, k_yaw: float = 0.15, depth: float = 0.02) -> None:
        self.env = cast(ModoInsertEnv, env.unwrapped if hasattr(env, "unwrapped") else env)
        self.k_yaw, self.depth = float(k_yaw), float(depth)

    def reset(self) -> None:
        """No memory between steps; kept for the same interface as the other experts."""

    def __call__(self, obs: Any = None) -> np.ndarray:
        """Next action for the current environment state (the observation argument is not needed)."""
        b = self.env.backend
        txy, yaw, _ = b.get_t_block_state()
        return insert_delta(txy, float(yaw), b.get_proprio_state()[:2], b.action_scale, self.k_yaw, self.depth)


SPIRAL_PERIOD = 60        # steps per sweep of the pressing point (1.2 s)
SPIRAL_RAMP = 50          # steps over which the sweep widens to SPIRAL_MAX
SPIRAL_MAX = 0.03         # m: widest sweep, each side of the aligned pressing point
SPIRAL_K_YAW = 0.25       # m per rad: the aligned pressing point (InsertExpert uses 0.15 and no sweep)


def spiral_offset(step: int, yaw: float, k_yaw: float = SPIRAL_K_YAW, period: int = SPIRAL_PERIOD,
                  ramp: int = SPIRAL_RAMP, max_offset: float = SPIRAL_MAX) -> float:
    """Pressing point (metres along the bar) at control step ``step``: a sweep from side to side around the
    yaw-aligned point ``k_yaw * yaw``, widening over the first ``ramp`` steps to ``max_offset``. This is the planar
    form of the spiral search used for peg-in-hole insertion: the sweep probes for the push that lets the stem
    into the slot instead of relying on the alignment alone."""
    r = max_offset * min(1.0, step / ramp)
    return float(k_yaw * yaw + r * np.sin(2 * np.pi * step / period))


__all__ = ["InsertExpert", "ModoInsertEnv", "insert_delta", "spiral_offset"]

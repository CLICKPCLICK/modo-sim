# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Arm-view frames for pixel world models: Push-T states drawn in the SO-ARM100 scene (issue #467). [EXPERIMENTAL]

On real robots the arm often hides part of the object. :class:`ArmView` draws a Push-T state as the top camera sees
it in the scene of ``ModoArmPushT-v0``: the block, and the pusher held by the SO-ARM100, whose joints are solved
with that environment's inverse kinematics so the arm's tip is over the pusher. Only the picture changes; the
state, and so the physics, are Push-T's.

:meth:`ArmView.occlusion` measures how much of the block the arm hides in a frame: the share of the block's pixels
that are visible with the arm hidden and covered by the arm when it is drawn (from MuJoCo's segmentation render,
so it is exact up to pixels).

``run_benchmark(..., view="arm")`` gives a pixel world model its context frames from :class:`ArmView` and records
each episode's occlusion (the mean over its context frames); :func:`occlusion_levels` reports fidelity per
occlusion level.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import mujoco
import numpy as np

ARM_GROUP = 4                       # geom group the arm is moved to in this private copy of the scene
LEVEL_EDGES = (0.0, 0.05, 0.25, 1.0)  # occlusion levels: none or little, partial, heavy


class ArmView:
    """Renders Push-T states (11 numbers, as in ``ModoPushT-v0``) in the SO-ARM100 scene."""

    def __init__(self) -> None:
        from modo_sim.env.arm_push_t import HOME, ModoArmPushTEnv

        self.env = ModoArmPushTEnv(obs_mode="state")
        self.env.reset(seed=0)
        b = self.env.backend
        self.model, self.data = b.model, b.data
        m = self.model
        body = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or "" for g in range(m.ngeom)]
        self.arm_geoms = np.array([g for g in range(m.ngeom) if body[g].startswith("arm_")])
        self.block_geoms = np.array([g for g in range(m.ngeom) if body[g] == "t_block"])
        m.geom_group[self.arm_geoms] = ARM_GROUP
        self._home = np.asarray(HOME, float).copy()
        self._q = self._home.copy()
        self._renderers: dict[tuple[int, int, bool], mujoco.Renderer] = {}
        self._with_arm = mujoco.MjvOption()
        self._with_arm.geomgroup[ARM_GROUP] = 1
        self._no_arm = mujoco.MjvOption()
        self._no_arm.geomgroup[ARM_GROUP] = 0

    def _renderer(self, width: int, height: int, segmentation: bool) -> mujoco.Renderer:
        key = (int(width), int(height), bool(segmentation))
        if key not in self._renderers:
            r = mujoco.Renderer(self.model, height=int(height), width=int(width))
            if segmentation:
                r.enable_segmentation_rendering()
            self._renderers[key] = r
        return self._renderers[key]

    def set_state(self, state: np.ndarray) -> None:
        """Pose the block, the pusher and the arm (inverse kinematics, warm-started from the last pose)."""
        s = np.asarray(state, float)
        b, d = self.env.backend, self.data
        q = b._qpos_idx
        d.qpos[q["t_x"]], d.qpos[q["t_y"]] = s[4], s[5]
        d.qpos[q["t_yaw"]] = np.arctan2(s[7], s[6])
        d.qpos[q["pusher_x"]], d.qpos[q["pusher_y"]] = s[0], s[1]
        self._q = self.env.solve_ik(s[:2], self._q, iterations=30)
        d.qpos[self.env._qadr] = self._q
        d.qpos[self.env._roll_adr] = 0.0
        mujoco.mj_forward(self.model, d)

    def render(self, state: np.ndarray, width: int = 96, height: int = 96) -> np.ndarray:
        """The top-camera frame ``(height, width, 3)`` uint8 of ``state`` with the arm drawn."""
        self.set_state(state)
        r = self._renderer(width, height, False)
        r.update_scene(self.data, camera="top_cam", scene_option=self._with_arm)
        return np.array(r.render(), dtype=np.uint8, copy=True)

    def _block_pixels(self, width: int, height: int, option: mujoco.MjvOption) -> np.ndarray:
        r = self._renderer(width, height, True)
        r.update_scene(self.data, camera="top_cam", scene_option=option)
        seg = r.render()
        return (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg[..., 0], self.block_geoms)

    def occlusion(self, state: np.ndarray, width: int = 96, height: int = 96) -> float:
        """Share of the block's visible pixels that the arm covers in the frame of ``state`` (0 to 1)."""
        self.set_state(state)
        free = self._block_pixels(width, height, self._no_arm)
        if not free.any():
            return 0.0
        seen = self._block_pixels(width, height, self._with_arm)
        return float(1.0 - (seen & free).sum() / free.sum())

    def frames(self, states: np.ndarray, width: int = 96, height: int = 96) -> tuple[np.ndarray, np.ndarray]:
        """Frames ``(n, height, width, 3)`` and occlusion ``(n,)`` for consecutive states ``(n, 11)``."""
        self._q = self._home.copy()
        out, occ = [], []
        for s in np.asarray(states):
            occ.append(self.occlusion(s, width, height))
            r = self._renderer(width, height, False)
            r.update_scene(self.data, camera="top_cam", scene_option=self._with_arm)
            out.append(np.array(r.render(), dtype=np.uint8, copy=True))
        return np.stack(out), np.array(occ)

    def close(self) -> None:
        for r in self._renderers.values():
            r.close()
        self._renderers.clear()
        self.env.close()


def occlusion_levels(rows: Sequence[dict[str, Any]], edges: Sequence[float] = LEVEL_EDGES,
                     success: float = 0.95) -> list[dict[str, Any]]:
    """Fidelity per occlusion level from the rows of an arm-view run (``run_benchmark(..., view="arm")``).

    Every (policy, start state) episode goes to the level its occlusion falls in (``edges[i] <= occlusion <
    edges[i+1]``, the last level closed). Per level: the episodes, their mean occlusion, the mean absolute gap
    between the world model's and physics' final coverage, and the share whose success (final coverage at least
    ``success``) the world model gets right.
    """
    occ: list[Any] = []
    gap: list[Any] = []
    agree: list[Any] = []
    for r in rows:
        if "occlusion_per_seed" not in r:
            raise ValueError(f"row of {r.get('policy')!r} has no occlusion_per_seed: run with view='arm'")
        g = np.asarray(r["gt_final_coverage_per_seed"], float)
        w = np.asarray(r["wm_final_coverage_per_seed"], float)
        occ.extend(r["occlusion_per_seed"])
        gap.extend(np.abs(w - g))
        agree.extend((w >= success) == (g >= success))
    o, gp, ag = np.asarray(occ), np.asarray(gap), np.asarray(agree, float)
    out = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        sel = (o >= lo) & ((o <= hi) if i == len(edges) - 2 else (o < hi))
        n = int(sel.sum())
        out.append({"level": [float(lo), float(hi)], "episodes": n,
                    "mean_occlusion": float(o[sel].mean()) if n else None,
                    "mean_abs_coverage_gap": float(np.nanmean(gp[sel])) if n else None,
                    "success_agreement": float(ag[sel].mean()) if n else None})
    return out


__all__ = ["ARM_GROUP", "LEVEL_EDGES", "ArmView", "occlusion_levels"]

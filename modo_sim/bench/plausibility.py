# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Physical plausibility of imagined rollouts (issue #251).

A world model can score well on coverage while producing poses no physics could: the block inside the pusher,
jumps larger than any push could cause, or a block that slides away when nothing touches it. This module counts
those three failures per imagined step, from the poses alone and the task's known shapes.

Checks (per step from pose ``t-1`` to pose ``t``; poses are ``(N, 6)``: pusher x, y, block x, y, cos, sin):

``penetration``
    The pusher disc overlaps the block footprint by more than ``penetration_tol_m``. Depth is the pusher radius
    minus the distance from the pusher centre to the footprint (the union of the block's boxes).
``teleport``
    The pusher moves more than ``max_pusher_step_m``, the block more than ``max_block_step_m``, or the block
    turns more than ``max_yaw_step_deg`` in one step.
``contactless_motion``
    The block moves more than ``still_tol_m`` (centre) while the pusher is farther than ``contact_gap_m`` from
    the footprint both before and after the step.

The default thresholds were set from physics rollouts of the scripted expert, random and hold policies (see
``docs/benchmark/plausibility.md``) with a margin, so that the simulator itself gives (near) zero rates. They are
not used in verdicts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Thresholds:
    """Limits of one step (20 ms). See the module docstring and ``docs/benchmark/plausibility.md``."""

    penetration_tol_m: float = 0.015
    max_pusher_step_m: float = 0.04
    max_block_step_m: float = 0.025
    max_yaw_step_deg: float = 20.0
    still_tol_m: float = 0.003
    contact_gap_m: float = 0.02


@dataclass(frozen=True)
class Shapes:
    """The pusher radius and the block footprint as boxes ``(centre_xy, half_extent_xy)`` in the block frame."""

    pusher_radius: float
    boxes: tuple[tuple[tuple[float, float], tuple[float, float]], ...]

    @classmethod
    def from_backend(cls, backend) -> Shapes:
        """Read both from a ``MujocoBackend`` (any pushing scene: T, L, U or posts)."""
        import mujoco

        gid = mujoco.mj_name2id(backend.model, mujoco.mjtObj.mjOBJ_GEOM, "pusher_geom")
        boxes = tuple((tuple(map(float, c)), tuple(map(float, h))) for c, h in backend.t_boxes)
        return cls(float(backend.model.geom_size[gid][0]), boxes)  # type: ignore[arg-type]


def footprint_distance(poses: np.ndarray, shapes: Shapes) -> np.ndarray:
    """Signed distance (m) from each pusher centre to the block footprint; negative inside. ``poses``: (N, 6)."""
    P = np.asarray(poses, np.float64)
    yaw = np.arctan2(P[:, 5], P[:, 4])
    c, s = np.cos(yaw), np.sin(yaw)
    dx, dy = P[:, 0] - P[:, 2], P[:, 1] - P[:, 3]
    local = np.stack([c * dx + s * dy, -s * dx + c * dy], 1)       # pusher centre in the block frame
    best = np.full(len(P), np.inf)
    for centre, half in shapes.boxes:
        q = np.abs(local - np.asarray(centre)) - np.asarray(half)
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        inside = np.minimum(np.max(q, axis=1), 0.0)
        best = np.minimum(best, outside + inside)
    return best


def step_flags(poses: np.ndarray, shapes: Shapes, th: Thresholds = Thresholds()) -> dict[str, np.ndarray]:
    """Boolean flags per step (length N-1) for each check, plus ``any``."""
    P = np.asarray(poses, np.float64)
    if P.ndim != 2 or P.shape[1] < 6 or len(P) < 2:
        raise ValueError("poses must be (N >= 2, 6)")
    dist = footprint_distance(P, shapes)
    depth = shapes.pusher_radius - dist
    pusher_step = np.linalg.norm(np.diff(P[:, 0:2], axis=0), axis=1)
    block_step = np.linalg.norm(np.diff(P[:, 2:4], axis=0), axis=1)
    yaw = np.arctan2(P[:, 5], P[:, 4])
    yaw_step = np.degrees(np.abs(np.angle(np.exp(1j * np.diff(yaw)))))
    gap = dist - shapes.pusher_radius
    far = (gap[:-1] > th.contact_gap_m) & (gap[1:] > th.contact_gap_m)
    flags = {
        "penetration": depth[1:] > th.penetration_tol_m,
        "teleport": (pusher_step > th.max_pusher_step_m) | (block_step > th.max_block_step_m)
                    | (yaw_step > th.max_yaw_step_deg),
        "contactless_motion": far & (block_step > th.still_tol_m),
    }
    flags["any"] = flags["penetration"] | flags["teleport"] | flags["contactless_motion"]
    return flags


CHECKS = ("penetration", "teleport", "contactless_motion", "any")


def plausibility(rollouts: list[np.ndarray], shapes: Shapes, th: Thresholds = Thresholds(),
                 start: int = 0) -> dict:
    """Rates over all steps of many rollouts (from index ``start``, e.g. the hand-over), and per-episode shares.

    Returns ``{"steps", "rates": {check: share of steps}, "episodes_with": {check: share of episodes with at least
    one flagged step}, "thresholds"}``. Non-finite poses are skipped (they are counted separately by the benchmark).
    """
    counts = dict.fromkeys(CHECKS, 0)
    episodes = dict.fromkeys(CHECKS, 0)
    steps, n_eps = 0, 0
    for poses in rollouts:
        P = np.asarray(poses, np.float64)[start:]
        P = P[np.all(np.isfinite(P[:, :6]), axis=1)]
        if len(P) < 2:
            continue
        f = step_flags(P, shapes, th)
        n_eps += 1
        steps += len(f["any"])
        for k in CHECKS:
            counts[k] += int(f[k].sum())
            episodes[k] += bool(f[k].any())
    return {"steps": steps, "episodes": n_eps,
            "rates": {k: (counts[k] / steps if steps else None) for k in CHECKS},
            "episodes_with": {k: (episodes[k] / n_eps if n_eps else None) for k in CHECKS},
            "thresholds": asdict(th)}


def plausibility_lines(block: dict | None) -> list[str]:
    """A short plain-language report of a ``plausibility`` block."""
    if not block or not block.get("steps"):
        return ["Physical plausibility: not available."]
    r = block["rates"]
    return [f"Physical plausibility ({block['steps']} imagined steps, {block['episodes']} episodes):",
            f"  penetration {r['penetration']:.4f}  teleport {r['teleport']:.4f}  "
            f"block moves without contact {r['contactless_motion']:.4f}  any {r['any']:.4f}"]

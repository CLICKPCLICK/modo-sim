# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Standard pose reader: the pose of the T block and the pusher from one ``top_cam`` frame.

World models that predict images instead of poses can be scored by the Fidelity Benchmark once their
frames are read the same way for every model. This reader needs no training. It knows the scene: the
overhead camera (0.92 m above the table, 45 degree vertical field of view, 128 x 128 pixels), the T block's
two boxes (2 mm to 42 mm above the table) and the colours of the block and the pusher.

* T block: a soft blue mask (bright blue over the brightest other channel, which also separates anti-aliased
  edge pixels from the green target and the dark rails) is matched with the block's projected silhouette, the union of the convex
  hulls of both boxes' eight corners, rendered with 4 x 4 sub-pixel samples. A coarse search over the yaw is
  refined by a pattern search over x, y and yaw.
* Pusher: the projected cylinder fitted to a soft red mask by pattern search, leaving out pixels that are
  partly blue (beside the block), started from the red centroid mapped to the table plane.

``read_pose(frame)`` returns the 6-D pose of the benchmark API, ``[pusher_x, pusher_y, t_x, t_y, cos, sin]``.
On 120 random rendered poses (none used for the fit) the block position error has a median of 0.5 mm and a
95th percentile under 2 mm (largest 4.1 mm, at a yaw where the block's darker sides weigh less in the mask);
yaw: median 0.25, largest 1.3 degrees; pusher: median 0.55 mm. Rendered frames show the scene one 2 ms
physics step before the state recorded with them (MuJoCo renders the positions computed at the start of the
last step), so a moving pusher is read about 1.5 mm behind its recorded position.
Pass ``prev`` (the previous pose) when reading a sequence: the search then starts there and is faster.
NumPy only.
"""

from __future__ import annotations

import math

import numpy as np

IMG = 128
CAM_H = 0.92                                   # top_cam height above the table (push_t.xml)
FOCAL = (IMG / 2) / math.tan(math.radians(45) / 2)
# Renders are 1.55% (columns) and 1.36% (rows) larger than this pinhole model; fitted on 30 rendered poses.
FOCAL_X, FOCAL_Y = FOCAL * 1.0155, FOCAL * 1.0136
CENTRE = IMG / 2                               # continuous pixel coordinates: pixel i spans [i, i + 1)
T_BOXES = (((0.0, 0.044), (0.09, 0.022)), ((0.0, -0.044), (0.022, 0.066)))  # (centre, half size) in the block frame
T_Z = (0.002, 0.042)                           # bottom and top of the block above the table
PUSHER_Z = 0.0233                              # effective height of the pusher's visible centroid (fitted on 30 renders)
SS = 4                                         # sub-samples per pixel side


def project(xyz: np.ndarray) -> np.ndarray:
    """World points (N, 3) in metres -> continuous pixel coordinates (N, 2) as (column, row)."""
    xyz = np.asarray(xyz, float)
    d = CAM_H - xyz[:, 2]
    return np.stack([CENTRE + FOCAL_X * xyz[:, 0] / d, CENTRE - FOCAL_Y * xyz[:, 1] / d], 1)


def _hull(p: np.ndarray) -> np.ndarray:
    """Convex hull of 2-D points, counter-clockwise (monotone chain)."""
    p = p[np.lexsort((p[:, 1], p[:, 0]))]
    def half(pts):
        out = []
        for q in pts:
            while len(out) >= 2 and ((out[-1][0] - out[-2][0]) * (q[1] - out[-2][1])
                                     - (out[-1][1] - out[-2][1]) * (q[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(q)
        return out
    lower, upper = half(p), half(p[::-1])
    return np.array(lower[:-1] + upper[:-1])


def _inside(hull: np.ndarray, pts: np.ndarray) -> np.ndarray:
    a, b = hull, np.roll(hull, -1, axis=0)
    e = b - a
    c = e[None, :, 0] * (pts[:, None, 1] - a[None, :, 1]) - e[None, :, 1] * (pts[:, None, 0] - a[None, :, 0])
    return np.all(c >= 0, axis=1)


def t_silhouette(x: float, y: float, yaw: float, window: tuple[int, int, int, int]) -> np.ndarray:
    """Fraction of each pixel covered by the block seen from top_cam, over ``window`` = (r0, r1, c0, c1)."""
    r0, r1, c0, c1 = window
    cs, sn = math.cos(yaw), math.sin(yaw)
    hulls = []
    for (cx, cy), (hx, hy) in T_BOXES:
        corners = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                bx, by = cx + sx * hx, cy + sy * hy
                wx, wy = x + cs * bx - sn * by, y + sn * bx + cs * by
                for z in T_Z:
                    corners.append((wx, wy, z))
        hulls.append(_hull(project(np.array(corners))))
    off = (np.arange(SS) + 0.5) / SS
    cols = (np.arange(c0, c1)[:, None] + off[None]).ravel()
    rows = (np.arange(r0, r1)[:, None] + off[None]).ravel()
    cc, rr = np.meshgrid(cols, rows)
    pts = np.stack([cc.ravel(), rr.ravel()], 1)
    inside = _inside(hulls[0], pts) | _inside(hulls[1], pts)
    h, w = r1 - r0, c1 - c0
    return inside.reshape(h, SS, w, SS).mean(axis=(1, 3))


def blue_mask(frame: np.ndarray) -> np.ndarray:
    f = frame.astype(np.float32)
    hue = np.clip((f[..., 2] - np.maximum(f[..., 0], f[..., 1]) - 20.0) / 80.0, 0.0, 1.0)  # table tiles reach 19, the block ~100
    return hue * np.clip((f[..., 2] - 150.0) / 60.0, 0.0, 1.0)  # the block is bright blue; the dark rails are not


def red_mask(frame: np.ndarray) -> np.ndarray:
    f = frame.astype(np.float32)
    return np.clip((f[..., 0] - f[..., 2]) / 176.0, 0.0, 1.0)


def _to_table(col: float, row: float, z: float) -> tuple[float, float]:
    d = CAM_H - z
    return (col - CENTRE) * d / FOCAL_X, (CENTRE - row) * d / FOCAL_Y


PUSHER_R, PUSHER_ZS = 0.022, (0.0, 0.044)    # pusher cylinder radius and its bottom and top above the table


def pusher_silhouette(x: float, y: float, window: tuple[int, int, int, int]) -> np.ndarray:
    """Fraction of each pixel covered by the pusher cylinder seen from top_cam, over ``window``."""
    r0, r1, c0, c1 = window
    ang = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    ring = np.stack([x + PUSHER_R * np.cos(ang), y + PUSHER_R * np.sin(ang)], 1)
    pts3 = np.concatenate([np.c_[ring, np.full(32, z)] for z in PUSHER_ZS])
    hull = _hull(project(pts3))
    off = (np.arange(SS) + 0.5) / SS
    cc, rr = np.meshgrid((np.arange(c0, c1)[:, None] + off[None]).ravel(), (np.arange(r0, r1)[:, None] + off[None]).ravel())
    inside = _inside(hull, np.stack([cc.ravel(), rr.ravel()], 1))
    return inside.reshape(r1 - r0, SS, c1 - c0, SS).mean(axis=(1, 3))


def read_pusher(frame: np.ndarray) -> tuple[float, float]:
    """Pusher x, y: silhouette fit to the red mask, ignoring pixels that are part blue (next to the block)."""
    m = red_mask(frame)
    if m.sum() < 1.0:
        return float("nan"), float("nan")
    rows, cols = np.indices(m.shape)
    cr, cc = (m * (rows + 0.5)).sum() / m.sum(), (m * (cols + 0.5)).sum() / m.sum()
    p = np.array(_to_table(cc, cr, PUSHER_Z))
    r0, r1 = max(0, int(cr) - 8), min(IMG, int(cr) + 9)
    c0, c1 = max(0, int(cc) - 8), min(IMG, int(cc) + 9)
    win = (r0, r1, c0, c1)
    target = m[r0:r1, c0:c1]
    valid = blue_mask(frame)[r0:r1, c0:c1] < 0.02

    def cost(q):
        return float((((pusher_silhouette(q[0], q[1], win) - target) ** 2) * valid).sum())

    c, step = cost(p), 0.002
    while step > 5e-5:
        improved = False
        for i in range(2):
            for sgn in (1, -1):
                q = p.copy()
                q[i] += sgn * step
                cq = cost(q)
                if cq < c:
                    c, p, improved = cq, q, True
        if not improved:
            step /= 2
    # The fitted cylinder reads 0.83% (x) and 0.61% (y) short of the true position: the darker side of the
    # rendered cylinder weighs less in the red mask. Correction fitted on 25 rendered poses.
    return float(p[0] / (1 - 0.0083)), float(p[1] / (1 - 0.0061))


def read_t(frame: np.ndarray, prev: tuple[float, float, float] | None = None) -> tuple[float, float, float]:
    """Block x, y (metres) and yaw (radians) from one frame."""
    m = blue_mask(frame)
    if m.sum() < 5.0:
        return float("nan"), float("nan"), float("nan")
    rows, cols = np.indices(m.shape)
    cr, cc = (m * (rows + 0.5)).sum() / m.sum(), (m * (cols + 0.5)).sum() / m.sum()
    r0, r1 = max(0, int(cr) - 30), min(IMG, int(cr) + 31)
    c0, c1 = max(0, int(cc) - 30), min(IMG, int(cc) + 31)
    win = (r0, r1, c0, c1)
    target = m[r0:r1, c0:c1]

    def cost(p):
        return float(((t_silhouette(p[0], p[1], p[2], win) - target) ** 2).sum())

    cx, cy = _to_table(cc, cr, T_Z[1])
    if prev is None or not np.all(np.isfinite(prev)):
        best: tuple[float, np.ndarray] | None = None
        for yaw in np.radians(np.arange(0, 360, 10)):
            ox, oy = 0.0068 * -math.sin(yaw), 0.0068 * math.cos(yaw)  # the T's area centroid lies 6.8 mm along +y of its frame
            p = np.array([cx - ox, cy - oy, yaw])
            c = cost(p)
            if best is None or c < best[0]:
                best = (c, p)
        assert best is not None
        c, p = best
        step = np.array([0.004, 0.004, math.radians(5)])
    else:
        p = np.array(prev, float)
        c = cost(p)
        step = np.array([0.002, 0.002, math.radians(2)])
    dirs = [np.eye(3)[i] * s for i in range(3) for s in (1, -1)] + [np.array([sx, sy, 0.0]) for sx in (1, -1) for sy in (1, -1)]
    first = step.copy()
    for _ in range(1 if prev is not None else 2):  # from scratch, a second pass leaves fewer stops in a local minimum
        step = first.copy()
        while step[0] > 5e-5:
            improved = False
            for dvec in dirs:
                q = p + dvec * step
                cq = cost(q)
                if cq < c:
                    c, p, improved = cq, q, True
            if not improved:
                step = step / 2
    return float(p[0]), float(p[1]), float(math.atan2(math.sin(p[2]), math.cos(p[2])))


def read_pose(frame: np.ndarray, prev: np.ndarray | None = None) -> np.ndarray:
    """The benchmark pose (6,) from one (128, 128, 3) uint8 top_cam frame; ``prev`` = the last pose read."""
    px, py = read_pusher(frame)
    prev_t = None if prev is None else (prev[2], prev[3], math.atan2(prev[5], prev[4]))
    tx, ty, yaw = read_t(frame, prev_t)
    return np.array([px, py, tx, ty, math.cos(yaw), math.sin(yaw)], np.float32)

# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Start a Modo episode from a photo of a real T on a table (issue #415). [EXPERIMENTAL]

Put a T on a table, take a photo from above and mark four or more points of the table whose positions are known
in Modo's frame (metres, origin at the centre of the goal T, for example the corners of a printed sheet). Then:

1. :func:`rectify` maps the photo onto Modo's overhead camera: the points give a homography (direct linear
   transform) from photo pixels to table coordinates, and every pixel of a 128 x 128 ``top_cam`` frame is sampled
   from the photo through it. A photo taken from any angle becomes the view of the table plane from Modo's camera.
2. :func:`recolour` (optional) paints pixels near the real T's and pusher's colours in Modo's block blue and pusher
   red, because the standard pose reader finds the block and the pusher by colour.
3. :func:`start_pose` reads the T pose (and the pusher, if it is in view) with the standard pose reader
   (``modo_sim.bench.pose_reader``) and returns the reset state ``{t_x, t_y, t_yaw, pusher_x, pusher_y}`` for
   ``env.reset(options={"start_pose": ...})``.

:func:`error_report` measures the whole chain on rendered frames with known poses, seen through random camera
tilts. Limits: the rectification is exact for points on the table; the top of a real T stands 4 cm above it and is
seen with some parallax from a tilted camera, which the report on renders does not include. A real T of another
size than Modo's 18 x 15 cm is read as Modo's T.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from modo_sim.bench import pose_reader as pr

T_RGB = (0.16, 0.44, 0.86)        # t_block_mat in push_t.xml
PUSHER_RGB = (0.92, 0.28, 0.22)   # pusher_mat
TABLE_HALF = 0.315                # the pusher's workspace half-width (Push-T's table and the reader's frame)


def homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """3 x 3 homography mapping ``src`` points (N >= 4, 2) to ``dst`` (N, 2), by the normalised direct linear
    transform (least squares for N > 4)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or len(src) < 4:
        raise ValueError("need at least four matching 2-D points")

    def norm(p):
        c = p.mean(0)
        s = np.sqrt(2) / max(np.mean(np.linalg.norm(p - c, axis=1)), 1e-12)
        return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])

    ts, td = norm(src), norm(dst)
    a = np.c_[src, np.ones(len(src))] @ ts.T
    b = np.c_[dst, np.ones(len(dst))] @ td.T
    rows = []
    for (x, y, w), (u, v, z) in zip(a, b):
        rows.append([0, 0, 0, -z * x, -z * y, -z * w, v * x, v * y, v * w])
        rows.append([z * x, z * y, z * w, 0, 0, 0, -u * x, -u * y, -u * w])
    _, sv, vt = np.linalg.svd(np.asarray(rows))
    if sv[-2] < 1e-9 * sv[0]:
        raise ValueError("the points are degenerate (three or more on a line)")
    h = np.linalg.inv(td) @ vt[-1].reshape(3, 3) @ ts
    return h / h[2, 2]


def apply_h(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ np.asarray(h, float).T
    return p[:, :2] / p[:, 2:3]


def table_to_pixels(xy: np.ndarray) -> np.ndarray:
    """Table points (N, 2) in metres -> continuous pixel coordinates of Modo's ``top_cam`` (column, row)."""
    xy = np.asarray(xy, float)
    return pr.project(np.c_[xy, np.zeros(len(xy))])


def _bilinear(img: np.ndarray, cols: np.ndarray, rows: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    c = np.clip(cols - 0.5, 0, w - 1.000001)
    r = np.clip(rows - 0.5, 0, h - 1.000001)
    c0, r0 = np.floor(c).astype(int), np.floor(r).astype(int)
    fc, fr = (c - c0)[..., None], (r - r0)[..., None]
    f = img.astype(np.float64)
    top = f[r0, c0] * (1 - fc) + f[r0, c0 + 1] * fc
    bot = f[r0 + 1, c0] * (1 - fc) + f[r0 + 1, c0 + 1] * fc
    out = top * (1 - fr) + bot * fr
    inside = (cols >= 0) & (cols <= w) & (rows >= 0) & (rows <= h)
    out[~inside] = 0
    return out


def rectify(photo: np.ndarray, points_px: Sequence[Sequence[float]] | np.ndarray,
            points_m: Sequence[Sequence[float]] | np.ndarray, size: int = pr.IMG) -> np.ndarray:
    """The photo as Modo's ``top_cam`` would see the table plane: a ``(size, size, 3)`` uint8 frame.

    ``points_px`` are photo pixels (column, row; pixel i spans [i, i + 1)) of table points whose positions in Modo's
    frame are ``points_m`` (metres).
    """
    if size != pr.IMG:
        raise ValueError(f"the pose reader reads {pr.IMG} x {pr.IMG} frames")
    photo_to_cam = homography(np.asarray(points_px, float), table_to_pixels(np.asarray(points_m, float)))
    cam_to_photo = np.linalg.inv(photo_to_cam)
    rows, cols = np.indices((size, size)) + 0.5
    src = apply_h(cam_to_photo, np.c_[cols.ravel(), rows.ravel()])
    out = _bilinear(np.asarray(photo)[..., :3], src[:, 0].reshape(size, size), src[:, 1].reshape(size, size))
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def recolour(frame: np.ndarray, t_rgb: Sequence[float] | None = None, pusher_rgb: Sequence[float] | None = None,
             tolerance: float = 60.0) -> np.ndarray:
    """Paint pixels within ``tolerance`` (RGB distance, 0-255 scale) of the real T's colour in Modo's block blue and
    of the real pusher's colour in Modo's pusher red. Colours are given as 0-255 RGB."""
    out = np.array(frame, copy=True)
    f = out[..., :3].astype(np.float64)
    for real, modo in ((t_rgb, T_RGB), (pusher_rgb, PUSHER_RGB)):
        if real is None:
            continue
        near = np.linalg.norm(f - np.asarray(real, float), axis=-1) <= tolerance
        out[near, :3] = np.rint(255 * np.asarray(modo)).astype(np.uint8)
    return out


def start_pose(frame: np.ndarray, pusher_xy: Sequence[float] | None = None) -> dict[str, float]:
    """The reset state of a ``top_cam`` frame: T pose from the pose reader; the pusher from the frame, or
    ``pusher_xy`` (metres) when given. Raises ValueError if the T is not found, or the pusher is neither found nor
    given, or the T lies outside the table."""
    tx, ty, yaw = pr.read_t(frame)
    if not np.isfinite([tx, ty, yaw]).all():
        raise ValueError("no T block found in the frame (is it blue, or recoloured?)")
    if max(abs(tx), abs(ty)) > TABLE_HALF:
        raise ValueError(f"the T is read at ({tx:.3f}, {ty:.3f}) m, outside the table")
    if pusher_xy is not None:
        px, py = float(pusher_xy[0]), float(pusher_xy[1])
    else:
        px, py = pr.read_pusher(frame)
        if not np.isfinite([px, py]).all():
            raise ValueError("no pusher found in the frame; pass pusher_xy")
    return {"t_x": float(tx), "t_y": float(ty), "t_yaw": float(yaw), "pusher_x": float(px), "pusher_y": float(py)}


def error_report(n: int = 20, seed: int = 0, tilt: float = 0.25) -> dict[str, Any]:
    """The chain on rendered frames with known poses: each frame is warped by a random homography (a camera turned
    and tilted by up to ``tilt`` in its projective terms), rectified back from the warped positions of the table's
    corners and read. Returns the errors per frame and their median and largest value."""
    import gymnasium as gym

    import modo_sim.env  # noqa: F401

    rng = np.random.default_rng(seed)
    env = gym.make("ModoPushT-v0", obs_mode="rgb_state").unwrapped
    corners = np.array([[-0.3, -0.3], [0.3, -0.3], [0.3, 0.3], [-0.3, 0.3]])
    rows = []
    try:
        for k in range(n):
            obs, _ = env.reset(seed=int(rng.integers(0, 2**31 - 1)))
            b = env.backend  # type: ignore[attr-defined]
            (txy, yaw, _), pusher = b.get_t_block_state(), b.get_proprio_state()[:2]
            photo, px = synthetic_photo(obs["rgb"], corners, rng, tilt)
            got = start_pose(rectify(photo, px, corners))
            rows.append({"t_xy_mm": float(1000 * np.hypot(got["t_x"] - txy[0], got["t_y"] - txy[1])),
                         "t_yaw_deg": float(np.degrees(abs(np.angle(np.exp(1j * (got["t_yaw"] - yaw)))))),
                         "pusher_mm": float(1000 * np.hypot(got["pusher_x"] - pusher[0], got["pusher_y"] - pusher[1]))})
    finally:
        env.close()
    summary = {k: {"median": float(np.median([r[k] for r in rows])), "max": float(np.max([r[k] for r in rows]))}
               for k in rows[0]}
    return {"frames": n, "seed": seed, "tilt": tilt, "summary": summary, "per_frame": rows}


def synthetic_photo(frame: np.ndarray, points_m: np.ndarray, rng: np.random.Generator, tilt: float = 0.25,
                    size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """A ``top_cam`` frame seen by another camera: warped by a random homography into a ``size`` x ``size`` image.
    Returns the image and the pixel positions of ``points_m`` in it."""
    cam = table_to_pixels(points_m)
    scale = size / pr.IMG
    h = np.array([[scale * (1 + rng.uniform(-tilt, tilt) / 2), rng.uniform(-tilt, tilt) * scale / 2, 0.0],
                  [rng.uniform(-tilt, tilt) * scale / 2, scale * (1 + rng.uniform(-tilt, tilt) / 2), 0.0],
                  [rng.uniform(-tilt, tilt) / (4 * pr.IMG), rng.uniform(-tilt, tilt) / (4 * pr.IMG), 1.0]])
    shift = np.array([[1, 0, size / 2], [0, 1, size / 2], [0, 0, 1]]) @ h @ np.array(
        [[1, 0, -pr.IMG / 2], [0, 1, -pr.IMG / 2], [0, 0, 1]])
    inv = np.linalg.inv(shift)
    rows, cols = np.indices((size, size)) + 0.5
    src = apply_h(inv, np.c_[cols.ravel(), rows.ravel()])
    img = _bilinear(np.asarray(frame)[..., :3], src[:, 0].reshape(size, size), src[:, 1].reshape(size, size))
    return np.clip(np.rint(img), 0, 255).astype(np.uint8), apply_h(shift, cam)


__all__ = ["error_report", "homography", "rectify", "recolour", "start_pose", "synthetic_photo", "table_to_pixels"]

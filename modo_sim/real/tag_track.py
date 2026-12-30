# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Track a hand-pushed T and the pusher tip from AprilTags in a phone video (issue #425).

The markerless home pipeline (``scripts/real2sim/home``) finds the block by colour. AprilTags make the same
recording cheaper to get right: print four table tags, one tag on the T and one on top of the pusher, film from
above, and every frame gives metric poses with no colour tuning.

* **Table tags** (ids ``TABLE_IDS``) sit at known positions on the table (metres, their centres). Their centres
  give the homography from the image to the table plane, so the camera need not look straight down.
* **Block tag** (``BLOCK_ID``) is stuck on the T's top with its centre at ``block_offset`` (metres, in the block
  frame: origin at the bar's centre, stem along -y, as in Modo) and its x axis along the bar.
* **Pusher tag** (``PUSHER_ID``) is on top of a pusher held upright; its centre is taken as the tip. A tag that
  stands ``h`` above the table and ``r`` from the image centre is off by about ``h * r / camera height``: keep the
  pusher short, or the camera high.

Tags are detected with OpenCV's ArUco module (``DICT_APRILTAG_36h11``). :func:`to_replay_track` writes the
per-clip ``clipNN_track.npz`` layout of ``scripts/real2sim/home/track.py`` (1 pixel = 1 mm of a top view), so
``scripts/real2sim/home/replay.py`` replays the pusher path in MuJoCo and gives the final-pose error unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

TABLE_IDS = (0, 1, 2, 3)
BLOCK_ID = 10
PUSHER_ID = 20
PX_PER_M = 1000.0          # the replay layout's top view: 1 px = 1 mm

__all__ = ["BLOCK_ID", "PUSHER_ID", "PX_PER_M", "TABLE_IDS", "TagSetup", "detect", "frame_poses", "track_frames",
           "to_replay_track"]


def _cv2() -> Any:
    import cv2

    if not hasattr(cv2, "aruco"):   # pragma: no cover
        raise ImportError("AprilTag detection needs OpenCV with the aruco module (opencv-contrib-python or >= 4.7)")
    return cv2


def detect(frame: np.ndarray) -> dict[int, np.ndarray]:
    """AprilTag 36h11 corners per id, ``(4, 2)`` pixels in OpenCV's order (top-left, top-right, bottom-right,
    bottom-left of the tag as printed)."""
    cv2 = _cv2()
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11),
                                  cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2).astype(np.float64) for i, c in zip(ids.ravel(), corners)}


@dataclass
class TagSetup:
    """Where the table tags are (metres) and where the block tag sits on the T."""

    table_xy: Mapping[int, Sequence[float]]
    block_offset: Sequence[float] = (0.0, 0.0)
    block_yaw_offset: float = 0.0
    ids: dict[str, int] = field(default_factory=lambda: {"block": BLOCK_ID, "pusher": PUSHER_ID})

    def __post_init__(self) -> None:
        if len(self.table_xy) < 4:
            raise ValueError("at least four table tags are needed for the image-to-table homography")


def _homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    cv2 = _cv2()
    H, _ = cv2.findHomography(src.astype(np.float32), dst.astype(np.float32), 0)
    if H is None:
        raise ValueError("table tags are degenerate (collinear?)")
    return H


def _apply(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def frame_poses(tags: Mapping[int, np.ndarray], setup: TagSetup, H: np.ndarray | None = None
                ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Block pose ``(x, y, yaw)`` (m, rad), pusher tip ``(x, y)`` and the homography used, or None for each part
    that is not seen. With ``H`` given (from an earlier frame), table tags may be hidden in this frame."""
    seen = [i for i in setup.table_xy if i in tags]
    if len(seen) >= 4:
        H = _homography(np.array([tags[i].mean(0) for i in seen]), np.array([setup.table_xy[i] for i in seen]))
    if H is None:
        return None, None, None
    block = pusher = None
    b = tags.get(setup.ids["block"])
    if b is not None:
        c = _apply(H, b)
        centre = c.mean(0)
        ex = (c[1] - c[0]) + (c[2] - c[3])          # the tag's x axis (top edge and bottom edge, left to right)
        ex = ex / np.linalg.norm(ex)
        yaw = float(np.arctan2(ex[1], ex[0])) + setup.block_yaw_offset
        cy, sy = np.cos(yaw), np.sin(yaw)
        ox, oy = setup.block_offset
        origin = centre - np.array([cy * ox - sy * oy, sy * ox + cy * oy])
        block = np.array([origin[0], origin[1], yaw])
    p = tags.get(setup.ids["pusher"])
    if p is not None:
        pusher = _apply(H, p).mean(0)
    return block, pusher, H


def track_frames(frames: Sequence[np.ndarray], setup: TagSetup) -> dict[str, np.ndarray]:
    """Per frame: block pose ``t`` (m, rad) and pusher tip (m), NaN where not seen."""
    T, TIP = [], []
    H = None
    for f in frames:
        block, tip, H2 = frame_poses(detect(np.asarray(f)), setup, H)
        H = H2 if H2 is not None else H
        T.append(block if block is not None else [np.nan] * 3)
        TIP.append(tip if tip is not None else [np.nan] * 2)
    return {"t": np.array(T, float), "tip": np.array(TIP, float)}


def _t_polygon(pose: np.ndarray, dims_m: Sequence[float]) -> list[np.ndarray]:
    Lb, Wb, Ls, Ws = dims_m
    bar = np.array([[-Lb / 2, -Wb / 2], [Lb / 2, -Wb / 2], [Lb / 2, Wb / 2], [-Lb / 2, Wb / 2]])
    stem = np.array([[-Ws / 2, -Wb / 2 - Ls], [Ws / 2, -Wb / 2 - Ls], [Ws / 2, -Wb / 2], [-Ws / 2, -Wb / 2]])
    c, s = np.cos(pose[2]), np.sin(pose[2])
    R = np.array([[c, -s], [s, c]])
    return [p @ R.T + pose[:2] for p in (bar, stem)]


def _dist_to_t(tip: np.ndarray, pose: np.ndarray, dims_m: Sequence[float]) -> float:
    """Distance (m) from the tip to the T's outline, 0 inside."""
    cv2 = _cv2()
    best = np.inf
    for poly in _t_polygon(pose, dims_m):
        d = cv2.pointPolygonTest(poly.astype(np.float32), (float(tip[0]), float(tip[1])), True)
        best = min(best, max(0.0, -d))
    return float(best)


def to_replay_track(track: Mapping[str, np.ndarray], dims_m: Sequence[float]) -> dict[str, np.ndarray]:
    """The ``clipNN_track.npz`` layout of the markerless tracker, as a top view with 1 px = 1 mm.

    ``replay.py`` turns pixels back into metres as ``(x, -y) * s`` and image yaw into Modo yaw as ``pi - yaw``, with
    ``s = bar length (m) / (template bar (px) * scale)``; with ``template.json`` holding ``dims_px = dims_m * 1000``
    and ``dims_cm``, and ``scale = 1``, that ``s`` is 1 mm per pixel.
    """
    t, tip = np.asarray(track["t"], float), np.asarray(track["tip"], float)
    ok = np.isfinite(t[:, 0])
    t_img = np.c_[t[:, 0] * PX_PER_M, -t[:, 1] * PX_PER_M, np.pi - t[:, 2]]
    tip_img = np.c_[tip[:, 0] * PX_PER_M, -tip[:, 1] * PX_PER_M]
    dist = np.array([_dist_to_t(tp, pose, dims_m) * PX_PER_M if ok[i] and np.isfinite(tp[0]) else np.inf
                     for i, (tp, pose) in enumerate(zip(tip, t))])
    return {"t": t_img, "iou": ok.astype(float), "inside": ok.astype(float), "tip": tip_img, "tip_dist": dist,
            "scale": np.array(1.0)}

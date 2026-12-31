# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""AprilTag tracking of a hand-pushed T (#425) on synthetic frames, and the hand-off to replay.py."""

from pathlib import Path
import sys

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
if not hasattr(cv2, "aruco"):
    pytest.skip("OpenCV without the aruco module", allow_module_level=True)

from modo_sim.real.tag_track import TagSetup, to_replay_track, track_frames  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TABLE = {0: (-0.25, -0.2), 1: (0.25, -0.2), 2: (0.25, 0.2), 3: (-0.25, 0.2)}
TAG_M = 0.04          # printed tag side (m), incl. its black border
DIMS_M = (0.132, 0.04, 0.14, 0.04)


def _H_table_to_image(tilt: float) -> np.ndarray:
    # 1000 px per metre, image y down, centre at (400, 300), plus a small perspective tilt
    H = np.array([[1000.0, 0, 400], [0, -1000.0, 300], [0, 0, 1]])
    return H @ np.array([[1, 0, 0], [0, 1, 0], [tilt, 0, 1]])


def _paste(img, tag_id, centre, yaw, H):
    marker = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), tag_id, 80)
    marker = cv2.copyMakeBorder(marker, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)    # white quiet zone
    s = TAG_M / 2 * 100 / 80                                                                # quiet zone included
    c, si = np.cos(yaw), np.sin(yaw)
    loc = np.array([[-s, s], [s, s], [s, -s], [-s, -s]])     # printed TL, TR, BR, BL; printed "up" = +y of the tag
    world = loc @ np.array([[c, si], [-si, c]]) + np.asarray(centre)
    pts = np.c_[world, np.ones(4)] @ H.T
    dst = (pts[:, :2] / pts[:, 2:3]).astype(np.float32)
    src = np.float32([[0, 0], [99, 0], [99, 99], [0, 99]])
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(marker, M, (img.shape[1], img.shape[0]), borderValue=0, flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full_like(marker, 255), M, (img.shape[1], img.shape[0]), borderValue=0)
    img[mask > 0] = warped[mask > 0]


def _frame(block, tip, offset, tilt=0.0):
    H = _H_table_to_image(tilt)
    img = np.full((600, 800), 255, np.uint8)
    for i, xy in TABLE.items():
        _paste(img, i, xy, 0.0, H)
    x, y, yaw = block
    c, s = np.cos(yaw), np.sin(yaw)
    centre = (x + c * offset[0] - s * offset[1], y + s * offset[0] + c * offset[1])
    _paste(img, 10, centre, yaw, H)
    _paste(img, 20, tip, 0.0, H)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


@pytest.mark.parametrize("tilt", [0.0, 0.15])
def test_poses_from_synthetic_frames(tilt):
    offset = (0.0, -0.03)
    truth = [((0.0, 0.0, 0.0), (-0.12, 0.0)), ((0.03, -0.01, 0.4), (-0.09, 0.01)), ((0.06, 0.02, -0.8), (0.1, 0.1))]
    frames = [_frame(b, t, offset, tilt) for b, t in truth]
    tr = track_frames(frames, TagSetup(TABLE, offset))
    for (b, t), got_b, got_t in zip(truth, tr["t"], tr["tip"]):
        assert np.hypot(*(got_b[:2] - b[:2])) < 0.003
        assert abs(np.angle(np.exp(1j * (got_b[2] - b[2])))) < np.radians(2)
        assert np.hypot(*(got_t - t)) < 0.003


def test_missing_tags_are_nan_and_feed_replay(tmp_path):
    frames = [_frame((0.0, 0.0, 0.0), (-0.09, 0.0), (0, 0)), np.full((600, 800, 3), 255, np.uint8)]
    tr = track_frames(frames, TagSetup(TABLE))
    assert np.isfinite(tr["t"][0]).all() and np.isnan(tr["t"][1]).all()
    rt = to_replay_track(tr, DIMS_M)
    assert rt["iou"].tolist() == [1.0, 0.0] and 0.0 < rt["tip_dist"][0] < 50.0
    sys.path.insert(0, str(ROOT / "scripts" / "real2sim" / "home"))
    import replay

    t_m, tip_m = replay.to_world(rt, 1.0 / 1000.0)
    assert np.allclose(t_m[0], [0.0, 0.0, 0.0], atol=0.003) and np.allclose(tip_m[0], [-0.09, 0.0], atol=0.003)
    with pytest.raises(ValueError):
        TagSetup({0: (0, 0)})

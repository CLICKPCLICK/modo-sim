# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Start state from a photo (issue #415), on synthetic renders with known poses."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

import modo_sim  # noqa: F401
from modo_sim.real import photo_start as ps

ROOT = Path(__file__).resolve().parents[1]
CORNERS = np.array([[-0.3, -0.3], [0.3, -0.3], [0.3, 0.3], [-0.3, 0.3]])


def _render(seed):
    env = gym.make("ModoPushT-v0", obs_mode="rgb_state").unwrapped
    obs, _ = env.reset(seed=seed)
    b = env.backend
    truth = {"t_xy": b.get_t_block_state()[0].copy(), "t_yaw": float(b.get_t_block_state()[1]),
             "pusher": b.get_proprio_state()[:2].copy()}
    env.close()
    return obs["rgb"], truth


def test_homography_recovers_a_known_map():
    rng = np.random.default_rng(0)
    h = np.array([[1.2, 0.1, 5.0], [-0.05, 0.9, -3.0], [1e-3, -2e-3, 1.0]])
    src = rng.uniform(0, 100, (6, 2))
    got = ps.homography(src, ps.apply_h(h, src))
    np.testing.assert_allclose(got, h, rtol=1e-6, atol=1e-8)
    with pytest.raises(ValueError, match="four"):
        ps.homography(src[:3], src[:3])
    with pytest.raises(ValueError, match="degenerate"):
        line = np.c_[np.arange(5.0), np.arange(5.0)]
        ps.homography(line, line)


def test_rectify_undoes_a_camera_tilt_and_reads_the_pose():
    frame, truth = _render(11)
    photo, px = ps.synthetic_photo(frame, CORNERS, np.random.default_rng(3))
    assert photo.shape == (256, 256, 3)
    back = ps.rectify(photo, px, CORNERS)
    assert np.mean(np.abs(back.astype(float) - frame.astype(float))) < 8.0      # resampling only
    pose = ps.start_pose(back)
    assert np.hypot(pose["t_x"] - truth["t_xy"][0], pose["t_y"] - truth["t_xy"][1]) < 0.003
    assert abs(np.angle(np.exp(1j * (pose["t_yaw"] - truth["t_yaw"])))) < np.radians(2)
    assert np.hypot(pose["pusher_x"] - truth["pusher"][0], pose["pusher_y"] - truth["pusher"][1]) < 0.003
    env = gym.make("ModoPushT-v0", obs_mode="state").unwrapped                    # the pose starts an episode
    obs, _ = env.reset(seed=0, options={"start_pose": pose})
    np.testing.assert_allclose(obs["state"][4:6], [pose["t_x"], pose["t_y"]], atol=1e-6)
    env.close()


def test_recolour_and_missing_parts():
    frame, _ = _render(12)
    grey = np.full_like(frame, 128)
    with pytest.raises(ValueError, match="no T block"):
        ps.start_pose(grey)
    # a green "real" T: repainted in Modo's blue, it is found again
    blue = (np.asarray(ps.T_RGB) * 255).round()
    green = frame.copy()
    near = np.linalg.norm(frame.astype(float) - blue, axis=-1) < 60
    green[near] = (40, 160, 60)
    pose = ps.start_pose(ps.recolour(green, t_rgb=(40, 160, 60), tolerance=5), pusher_xy=(0.0, -0.25))
    assert (pose["pusher_x"], pose["pusher_y"]) == (0.0, -0.25)
    assert np.isfinite(pose["t_x"])


def test_error_report_is_small():
    rep = ps.error_report(n=4, seed=1)
    assert rep["frames"] == 4 and len(rep["per_frame"]) == 4
    assert rep["summary"]["t_xy_mm"]["max"] < 3.0 and rep["summary"]["t_yaw_deg"]["max"] < 2.0


def test_example_script(tmp_path):
    spec = importlib.util.spec_from_file_location("start_from_photo", ROOT / "examples" / "start_from_photo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from PIL import Image

    frame, truth = _render(13)
    photo, px = ps.synthetic_photo(frame, CORNERS, np.random.default_rng(5))
    Image.fromarray(photo).save(tmp_path / "photo.png")
    args = ["--photo", str(tmp_path / "photo.png"), "--out", str(tmp_path / "start.json"),
            "--preview", str(tmp_path / "preview.png")]
    for (u, v), (x, y) in zip(px, CORNERS):
        args += ["--point", f"{u},{v}={x},{y}"]
    assert mod.main(args) == 0
    pose = json.loads((tmp_path / "start.json").read_text())
    assert np.hypot(pose["t_x"] - truth["t_xy"][0], pose["t_y"] - truth["t_xy"][1]) < 0.003
    assert Image.open(tmp_path / "preview.png").size == (256, 128)

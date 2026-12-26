# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Optional camera viewpoint shift (issue #129)."""
import gymnasium as gym
import numpy as np
import pytest

import modo_sim  # noqa: F401


def _run(seed=200000, steps=3, **kw):
    env = gym.make("ModoPushT-v0", obs_mode="rgb_state", **kw)
    obs, info = env.reset(seed=seed)
    F, S = [obs["rgb"]], [obs["state"]]
    for _ in range(steps):
        obs, *_ = env.step(np.array([0.4, 0.1], np.float32))
        F.append(obs["rgb"])
        S.append(obs["state"])
    env.close()
    return np.array(F), np.array(S), info


def test_default_frames_are_unchanged():
    a, sa, ia = _run()
    b, sb, _ = _run(camera_shift=0.0, camera_yaw=0.0)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(sa, sb)
    assert "camera_offset" not in ia


def test_shifted_frames_are_deterministic_and_physics_unchanged():
    plain, s0, _ = _run()
    a, sa, ia = _run(camera_shift=0.05, camera_yaw=10)
    b, sb, ib = _run(camera_shift=0.05, camera_yaw=10)
    np.testing.assert_array_equal(a, b)
    assert ia["camera_offset"] == ib["camera_offset"]
    assert np.hypot(ia["camera_offset"]["dx"], ia["camera_offset"]["dy"]) <= 0.05 + 1e-12
    assert abs(ia["camera_offset"]["yaw_deg"]) <= 10
    assert (a != plain).any()
    np.testing.assert_array_equal(sa, s0)                  # states and physics untouched
    _, _, ic = _run(seed=200001, camera_shift=0.05, camera_yaw=10)
    assert ic["camera_offset"] != ia["camera_offset"]


def test_camera_returns_to_nominal_between_episodes_and_bad_values_fail():
    env = gym.make("ModoPushT-v0", obs_mode="rgb_state", camera_shift=0.05).unwrapped
    pos0 = env._cam_nominal[0].copy()
    for s in range(3):
        env.reset(seed=s)
        assert np.linalg.norm(env.backend.model.cam_pos[env._cam_id][:2] - pos0[:2]) <= 0.05 + 1e-12
    env.close()
    with pytest.raises(ValueError):
        gym.make("ModoPushT-v0", camera_shift=-0.1)

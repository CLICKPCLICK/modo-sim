# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""ModoPushTGoal-v0: Push-T with a random target pose drawn from the reset seed."""

import sys
import warnings

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest

import modo_sim  # noqa: F401


def test_goal_env_passes_the_checker() -> None:
    env = gym.make("ModoPushTGoal-v0", obs_mode="state")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_env(env.unwrapped, skip_render_check=True)
    env.close()


def test_target_is_drawn_from_the_seed_and_reported() -> None:
    env = gym.make("ModoPushTGoal-v0", obs_mode="state")
    poses = []
    for seed in (1, 2, 3, 1):
        _, info = env.reset(seed=seed)
        xy, yaw = env.unwrapped.backend.get_target_pose()
        np.testing.assert_allclose(info["target_pose"], [xy[0], xy[1], yaw], atol=1e-6)
        assert np.all(np.abs(xy) <= 0.12 + 1e-6) and info["coverage"] <= 0.3
        poses.append(info["target_pose"])
    np.testing.assert_array_equal(poses[0], poses[3])            # same seed, same target
    assert len({tuple(np.round(p, 4)) for p in poses[:3]}) == 3   # different seeds, different targets
    env.close()


def test_push_t_target_stays_fixed() -> None:
    env = gym.make("ModoPushT-v0", obs_mode="state")
    for seed in (1, 2):
        env.reset(seed=seed)
        xy, yaw = env.unwrapped.backend.get_target_pose()
        assert np.allclose(xy, 0.0) and abs(yaw) < 1e-9
    env.close()


def test_target_is_drawn_in_the_image() -> None:
    a = gym.make("ModoPushTGoal-v0", obs_mode="rgb_state")
    obs1, _ = a.reset(seed=1)
    obs2, _ = a.reset(seed=2)
    assert obs1["rgb"].shape == (128, 128, 3) and not np.array_equal(obs1["rgb"], obs2["rgb"])
    a.close()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="expert success is checked on Linux only")
def test_expert_reaches_a_random_target() -> None:
    from modo_sim.experts import PushTExpert

    env = gym.make("ModoPushTGoal-v0", obs_mode="state")
    obs, info = env.reset(seed=200000)
    expert = PushTExpert(env.unwrapped.backend)
    for _ in range(300):
        obs, _, terminated, truncated, info = env.step(expert(obs))
        if terminated or truncated:
            break
    env.close()
    assert info["is_success"]

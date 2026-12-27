# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""ModoArmReach-v0 [EXPERIMENTAL] (issue #61): SO-ARM100 reaching with joint position control."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium.utils.env_checker import check_env

import modo_sim  # noqa: F401
from modo_sim.env.arm_reach import MIN_HEIGHT, ArmReachExpert


def _run(env, policy, seed, steps=200):
    obs, info = env.reset(seed=seed)
    for _ in range(steps):
        obs, r, term, trunc, info = env.step(policy(obs))
        if term or trunc:
            break
    return info


def test_check_env():
    check_env(gym.make("ModoArmReach-v0").unwrapped, skip_render_check=True)


def test_scripted_controller_reaches_the_target_on_most_seeds():
    env = gym.make("ModoArmReach-v0")
    wins = sum(_run(env, ArmReachExpert(env.unwrapped), s)["is_success"] for s in range(10))
    assert wins >= 9, wins


def test_random_actions_rarely_reach():
    env = gym.make("ModoArmReach-v0")
    rng = np.random.default_rng(0)
    wins = sum(_run(env, lambda o: rng.uniform(-1, 1, 5).astype(np.float32), s, 60)["is_success"] for s in range(5))
    assert wins <= 1


def test_targets_are_reachable_above_the_table_and_seeded():
    env = gym.make("ModoArmReach-v0")
    a, b, c = (env.reset(seed=s)[0]["state"] for s in (3, 3, 4))
    assert np.array_equal(a, b) and not np.array_equal(a[13:], c[13:])
    for s in range(20):
        obs = env.reset(seed=s)[0]["state"]
        assert obs[15] > MIN_HEIGHT and obs.shape == (16,)


def test_actions_move_the_joint_targets():
    env = gym.make("ModoArmReach-v0")
    obs0 = env.reset(seed=0)[0]["state"]
    for _ in range(5):
        obs = env.step(np.array([1, 0, 0, 0, 0], np.float32))[0]["state"]
    assert obs[0] > obs0[0] + 0.1         # the rotation joint followed its target


def test_rgb_state_observations():
    env = gym.make("ModoArmReach-v0", obs_mode="rgb_state")
    obs, _ = env.reset(seed=0)
    assert obs["rgb"].shape == (128, 128, 3) and obs["rgb"].dtype == np.uint8 and obs["state"].shape == (16,)
    assert env.observation_space.contains(obs)
    env.close()

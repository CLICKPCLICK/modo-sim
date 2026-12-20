# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest

import modo_sim.env  # noqa: F401
from modo_sim.env.pick_place import CUBE_HALF, PickPlaceExpert


def test_check_env_state() -> None:
    env = gym.make("ModoPickPlace-v0")
    check_env(env.unwrapped)


def test_check_env_rgb() -> None:
    try:
        env = gym.make("ModoPickPlace-v0", obs_mode="rgb_state", width=64, height=64)
        obs, _ = env.reset(seed=0)
    except Exception as e:  # no OpenGL on this machine
        pytest.skip(f"rendering unavailable: {e}")
    assert obs["rgb"].shape == (64, 64, 3) and obs["rgb"].dtype == np.uint8


def _run(eps: float, seeds: range) -> float:
    env = gym.make("ModoPickPlace-v0")
    wins = 0
    for s in seeds:
        obs, _ = env.reset(seed=s)
        expert = PickPlaceExpert(eps, seed=s)
        for _ in range(250):
            obs, _, done, trunc, info = env.step(expert(obs["state"]))
            if done or trunc:
                break
        wins += info["is_success"]
    return wins / len(seeds)


def test_clean_expert_solves_the_task() -> None:
    assert _run(0.0, range(10)) >= 0.9


def test_noise_lowers_success() -> None:
    assert _run(0.5, range(6)) < _run(0.0, range(6))


def test_pushing_alone_cannot_succeed() -> None:
    """The platform is 3 cm tall: a cube that is never lifted never counts as placed."""
    env = gym.make("ModoPickPlace-v0")
    obs, info = env.reset(seed=3)
    for _ in range(100):
        obs, _, _, _, info = env.step(np.array([0.0, 0.0, -1.0, -1.0], np.float32))
    assert obs["state"][6] == pytest.approx(CUBE_HALF, abs=0.005)
    assert not info["placed"]

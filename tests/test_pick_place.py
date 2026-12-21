# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest

import modo_sim.env  # noqa: F401
from modo_sim.env.pick_place import CUBE_HALF, PickPlaceExpert


def test_check_env_state() -> None:
    env = gym.make("ModoPickPlace-v1")
    check_env(env.unwrapped)


def test_check_env_rgb() -> None:
    try:
        env = gym.make("ModoPickPlace-v1", obs_mode="rgb_state", width=64, height=64)
        obs, _ = env.reset(seed=0)
    except Exception as e:  # no OpenGL on this machine
        pytest.skip(f"rendering unavailable: {e}")
    assert obs["rgb"].shape == (64, 64, 3) and obs["rgb"].dtype == np.uint8


def _run(eps: float, seeds: range) -> float:
    env = gym.make("ModoPickPlace-v1")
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
    env = gym.make("ModoPickPlace-v1")
    obs, info = env.reset(seed=3)
    for _ in range(100):
        obs, _, _, _, info = env.step(np.array([0.0, 0.0, -1.0, -1.0], np.float32))
    assert obs["state"][6] == pytest.approx(CUBE_HALF, abs=0.005)
    assert not info["placed"]


def test_progress_is_zero_at_start_and_one_when_placed() -> None:
    from modo_sim.env.pick_place import GOAL_Z, progress

    env = gym.make("ModoPickPlace-v1")
    obs, info = env.reset(seed=5)
    start = obs["state"]
    assert info["progress"] == pytest.approx(0.0, abs=1e-3)
    placed = start.copy()
    placed[4:7] = [start[11], start[12], GOAL_Z]
    assert progress(placed, start) == pytest.approx(1.0)


def test_policy_pool_spreads_out() -> None:
    """The pool must not be tied: the clean expert beats push_only, which beats hold."""
    from modo_sim.env.pick_place import benchmark_policies

    env = gym.make("ModoPickPlace-v1")
    pool, score = benchmark_policies(), {}
    for name in ("expert_eps0", "push_only", "hold"):
        vals = []
        for s in range(4):
            obs, _ = env.reset(seed=200 + s)
            pol = pool[name](s)
            for _ in range(100):
                obs, _, _, _, info = env.step(pol(obs["state"]))
            vals.append(info["progress"])
        score[name] = np.mean(vals)
    assert score["expert_eps0"] > score["push_only"] > score["hold"]


def test_world_model_config_knows_the_task() -> None:
    import torch

    from modo_sim.neural.world_model import ModoWorldModel, WorldModelConfig

    m = ModoWorldModel(WorldModelConfig(task="pick_place", action_dim=4))
    z = m.encoder(torch.zeros(2, 3, 64, 64))
    assert m.read_pose(z).shape == (2, 11)
    old = ModoWorldModel(WorldModelConfig())  # Push-T checkpoints keep their 6-D pose
    assert old.read_pose(z).shape == (2, 6)


def test_v0_keeps_the_0_8_0_success_rule() -> None:
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        env = gym.make("ModoPickPlace-v0")
    assert env.unwrapped.release_width is None

# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""make_vec on every registered Modo task, with state and rgb_state observations (issue #162)."""
import sys

import gymnasium as gym
import numpy as np
import pytest

import modo_sim

pytestmark = pytest.mark.filterwarnings("ignore:.*ModoPickPlace-v0 is out of date")  # kept registered on purpose

TASKS = sorted(k for k in gym.registry if k.startswith("Modo"))
N = 2


def _rollout(envs, seed, steps=3):
    """Observations of a seeded reset and a few fixed actions, as one flat list of arrays."""
    obs, _ = envs.reset(seed=seed)
    out = [obs]
    rng = np.random.default_rng(0)
    for _ in range(steps):
        a = rng.uniform(-1, 1, envs.action_space.shape).astype(np.float32)
        obs, reward, term, trunc, _ = envs.step(a)
        out += [obs, reward]
    flat = []
    for o in out:
        flat += [o[k] for k in sorted(o)] if isinstance(o, dict) else [o]
    return [np.asarray(x) for x in flat]


def _check(mode, task, obs_mode):
    envs = modo_sim.make_vec(num_envs=N, vectorization_mode=mode, env_id=task, obs_mode=obs_mode)
    try:
        single = gym.make(task, obs_mode=obs_mode)
        assert envs.num_envs == N
        assert envs.single_observation_space == single.observation_space
        assert envs.single_action_space == single.action_space
        single.close()
        a, b = _rollout(envs, 7), _rollout(envs, 7)
        for x, y in zip(a, b):                       # the same seed gives the same batch
            np.testing.assert_array_equal(x, y)
        obs, _ = envs.reset(seed=7)
        state = obs["state"]
        assert state.shape == (N, *single.observation_space["state"].shape)
        assert not np.array_equal(state[0], state[1])   # seed 7 and seed 8: the copies differ
        if obs_mode == "rgb_state":
            assert obs["rgb"].shape[0] == N and obs["rgb"].dtype == np.uint8
    finally:
        envs.close()


def test_every_modo_task_is_covered():
    assert {"ModoPushT-v0", "ModoPickPlace-v1"} <= set(TASKS)


@pytest.mark.parametrize("obs_mode", ["state", "rgb_state"])
@pytest.mark.parametrize("task", TASKS)
def test_sync_vector_env(task, obs_mode):
    _check("sync", task, obs_mode)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="async (spawned worker processes) is tested on Linux")
@pytest.mark.parametrize("obs_mode", ["state", "rgb_state"])
@pytest.mark.parametrize("task", TASKS)
def test_async_vector_env(task, obs_mode):
    _check("async", task, obs_mode)


def test_vector_matches_single_envs_with_consecutive_seeds():
    envs = modo_sim.make_vec(num_envs=N, vectorization_mode="sync", obs_mode="state")
    obs, _ = envs.reset(seed=100)
    for i in range(N):
        single = gym.make("ModoPushT-v0", obs_mode="state")
        s, _ = single.reset(seed=100 + i)
        np.testing.assert_array_equal(obs["state"][i], s["state"])
        single.close()
    envs.close()

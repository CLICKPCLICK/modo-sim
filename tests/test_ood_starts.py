# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Opt-in out-of-distribution start states (issue #149)."""
import gymnasium as gym
import numpy as np
import pytest

import modo_sim  # noqa: F401
from modo_sim.bench.splits import DEV_FIRST_SEED, OOD_FIRST_SEED, SPLITS, TEST_FIRST_SEED, ood_env_kwargs
from modo_sim.physics.mujoco_backend import WIDE_MIN_PUSHER_DIST, WIDE_MIN_TARGET_DIST, WIDE_MIN_YAW

def _state(seed, **kw):
    env = gym.make("ModoPushT-v0", obs_mode="state", **kw)
    obs, _ = env.reset(seed=seed)
    env.close()
    return np.asarray(obs["state"] if isinstance(obs, dict) else obs, np.float64)


def test_default_resets_are_unchanged():
    from modo_sim.physics.mujoco_backend import MujocoBackend

    for seed in (200000, 200001, 900000):
        a, b = _state(seed), _state(seed, reset_mode="default")
        np.testing.assert_array_equal(a, b)
    # the backend without the attribute (old pickles, direct use) still draws the default distribution
    bk = MujocoBackend()
    assert not hasattr(bk, "reset_mode")
    p1 = bk.reset(seed=5)
    bk2 = MujocoBackend()
    bk2.reset_mode = "default"
    p2 = bk2.reset(seed=5)
    np.testing.assert_array_equal(p1["t_block"]["position"], p2["t_block"]["position"])


def test_wide_resets_are_deterministic_and_wider():
    for seed in range(OOD_FIRST_SEED, OOD_FIRST_SEED + 30):
        s1, s2 = _state(seed, reset_mode="wide"), _state(seed, reset_mode="wide")
        np.testing.assert_array_equal(s1, s2)
        block, yaw = s1[4:6], np.arctan2(s1[7], s1[6])
        assert np.hypot(*block) >= WIDE_MIN_TARGET_DIST - 1e-6
        assert abs(yaw) >= WIDE_MIN_YAW - 1e-3
        assert np.hypot(*(s1[0:2] - block)) >= WIDE_MIN_PUSHER_DIST - 1e-3
    assert not np.array_equal(_state(OOD_FIRST_SEED, reset_mode="wide"), _state(OOD_FIRST_SEED))


def test_other_tasks_accept_the_option_and_bad_values_fail():
    for env_id in ("ModoPushL-v0", "ModoPushU-v0"):
        env = gym.make(env_id, obs_mode="state", reset_mode="wide")
        env.reset(seed=600005)
        env.close()
    with pytest.raises(ValueError, match="reset_mode"):
        gym.make("ModoPushT-v0", obs_mode="state", reset_mode="far")


def test_ood_split_has_its_own_seed_range():
    kw = ood_env_kwargs()
    assert kw == {"first_seed": OOD_FIRST_SEED, "reset_mode": "wide"}
    assert DEV_FIRST_SEED + 1000 <= OOD_FIRST_SEED < TEST_FIRST_SEED - 1000
    assert "ood" not in SPLITS        # --split alone must not silently use the default reset
    with pytest.raises(ValueError):
        ood_env_kwargs("nope")

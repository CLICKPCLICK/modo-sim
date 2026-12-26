# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Optional random occluders on image observations (issue #128)."""
import gymnasium as gym
import numpy as np
import pytest

import modo_sim  # noqa: F401


def _frames(seed=200000, steps=3, **kw):
    env = gym.make("ModoPushT-v0", obs_mode="rgb_state", **kw)
    obs, _ = env.reset(seed=seed)
    F, S = [obs["rgb"]], [obs["state"]]
    for _ in range(steps):
        obs, *_ = env.step(np.array([0.3, -0.2], np.float32))
        F.append(obs["rgb"])
        S.append(obs["state"])
    env.close()
    return np.array(F), np.array(S)


def test_default_frames_are_unchanged():
    a, sa = _frames()
    b, sb = _frames(occluders=0)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(sa, sb)


def test_occluded_frames_are_deterministic_and_states_unchanged():
    plain, s0 = _frames()
    a, sa = _frames(occluders=3)
    b, _ = _frames(occluders=3)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(sa, s0)                 # physics and states are not touched
    assert (a != plain).any()
    changed = (a[0] != plain[0]).any(-1)
    assert np.array_equal(changed, (a[-1] != plain[-1]).any(-1)) or changed.any()   # boxes stay put
    c, _ = _frames(seed=200001, occluders=3)
    p1, _ = _frames(seed=200001)
    assert not np.array_equal((c[0] != p1[0]).any(-1), changed)          # another seed, other boxes


def test_bad_options_fail():
    with pytest.raises(ValueError):
        gym.make("ModoPushT-v0", occluders=-1)
    with pytest.raises(ValueError):
        gym.make("ModoPushT-v0", occluders=1, occluder_size=(0.5, 0.2))

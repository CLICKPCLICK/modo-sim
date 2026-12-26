# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Opt-in domain randomisation of block mass and friction (issue #155)."""
import gymnasium as gym
import numpy as np
import pytest

import modo_sim  # noqa: F401


def _run(seed=200000, steps=20, **kw):
    env = gym.make("ModoPushT-v0", obs_mode="state", **kw)
    obs, info = env.reset(seed=seed)
    rng = np.random.default_rng(0)
    S = [obs["state"]]
    for _ in range(steps):
        obs, _, _, _, info2 = env.step(rng.uniform(-1, 1, 2).astype(np.float32))
        S.append(obs["state"])
    env.close()
    return np.array(S), info, info2


def test_defaults_are_byte_identical():
    a, ia, _ = _run()
    b, ib, _ = _run(mass_range=None, friction_range=None)
    np.testing.assert_array_equal(a, b)
    assert "domain" not in ia


def test_sampled_values_are_deterministic_and_reported():
    a, ia, sa = _run(mass_range=(0.5, 2.0), friction_range=(0.5, 1.5))
    b, ib, _ = _run(mass_range=(0.5, 2.0), friction_range=(0.5, 1.5))
    np.testing.assert_array_equal(a, b)
    assert ia["domain"] == ib["domain"] == sa["domain"]
    assert 0.5 <= ia["domain"]["mass_scale"] <= 2.0 and 0.5 <= ia["domain"]["friction_scale"] <= 1.5
    _, ic, _ = _run(seed=200001, mass_range=(0.5, 2.0), friction_range=(0.5, 1.5))
    assert ic["domain"] != ia["domain"]


def test_the_same_start_state_but_different_physics():
    nominal, _, _ = _run()
    heavy, info, _ = _run(mass_range=(3.0, 3.0))
    np.testing.assert_array_equal(nominal[0], heavy[0])           # the start draw is unchanged
    assert info["domain"]["mass_scale"] == 3.0 and info["domain"]["friction_scale"] == 1.0
    env = gym.make("ModoPushT-v0", obs_mode="state", mass_range=(3.0, 3.0)).unwrapped
    m0 = env._nominal["mass"]
    env.reset(seed=1)
    assert env.backend.model.body_mass[env._t_body] == pytest.approx(3 * m0)
    env.close()


def test_values_do_not_accumulate_and_bad_ranges_fail():
    env = gym.make("ModoPushT-v0", obs_mode="state", friction_range=(2.0, 2.0)).unwrapped
    for s in range(3):
        env.reset(seed=s)
    np.testing.assert_allclose(env.backend.model.dof_frictionloss[env._t_dofs], 2 * env._nominal["frictionloss"])
    env.close()
    for bad in ((0.0, 1.0), (2.0, 1.0), (1.0,)):
        with pytest.raises(ValueError):
            gym.make("ModoPushT-v0", obs_mode="state", mass_range=bad)

# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The matched-noise velocity oracle: same poses as physics, velocities = truth + finite-difference-sized noise."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from modo_sim.bench.world_model_api import NoisyVelocityOracle, PhysicsOracle, load_world_model

ERR = Path(__file__).resolve().parents[1] / "modo_sim" / "bench" / "fd_velocity_error.json"


def _states(seed: int = 0) -> np.ndarray:
    import gymnasium as gym

    import modo_sim  # noqa: F401

    env = gym.make("ModoPushT-v0", obs_mode="state")
    obs, _ = env.reset(seed=seed)
    st = [obs["state"]]
    for _ in range(3):
        obs, *_ = env.step(env.action_space.sample() * 0)
        st.append(obs["state"])
    env.close()
    return np.asarray(st, np.float32)


def test_error_file_is_measured_on_training_seeds():
    d = json.loads(ERR.read_text())
    assert d["first_seed"] + d["episodes_per_policy"] < 200_000
    assert set(d["components"]) == {"pusher_vx", "pusher_vy", "block_vx", "block_vy", "block_w"}
    assert all(c["rms"] > 0 for c in d["components"].values())


def test_poses_match_physics_and_noise_has_the_measured_size():
    s = _states()
    oracle, noisy = PhysicsOracle(), NoisyVelocityOracle()
    p0 = oracle.reset(None, None, s)
    p1 = noisy.reset(None, None, s)
    np.testing.assert_array_equal(p0, p1)
    rng = np.random.default_rng(1)
    errs = []
    for _ in range(400):
        a = rng.uniform(-0.01, 0.01, 2).astype(np.float32)
        np.testing.assert_array_equal(oracle.step(a), noisy.step(a))   # dynamics untouched
        st = noisy.full_state()
        errs.append(noisy.velocity() - st[[2, 3, 8, 9, 10]])
    sd = np.std(errs, axis=0)
    np.testing.assert_allclose(sd, noisy.sigma, rtol=0.2)


def test_reproducible_per_start_state_and_scale():
    s = _states()
    a, b = NoisyVelocityOracle(), NoisyVelocityOracle()
    a.reset(None, None, s)
    b.reset(None, None, s)
    act = np.zeros(2, np.float32)
    a.step(act)
    b.step(act)
    np.testing.assert_array_equal(a.velocity(), b.velocity())
    half = load_world_model("oracle-noisy-velocity:0.5")
    assert isinstance(half, NoisyVelocityOracle) and half.predicts_velocity
    np.testing.assert_allclose(half.sigma, 0.5 * NoisyVelocityOracle().sigma)
    assert half.name.endswith("_x0.5")
    assert load_world_model("oracle-noisy-velocity").name == "oracle_physics_noisy_velocity"


def test_arm_task_is_refused():
    with pytest.raises(ValueError, match="planar"):
        load_world_model("oracle-noisy-velocity", env_id="ModoArmPushT-v0")

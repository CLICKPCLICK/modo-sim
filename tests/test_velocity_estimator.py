# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import modo_sim  # noqa: E402,F401
from fidelity import RandomPolicy, to_delta  # noqa: E402

from modo_sim.neural.velocity import VEL_IDX, LinearVelocityEstimator  # noqa: E402
from modo_sim.neural.world_model import pose_to_state  # noqa: E402
from modo_sim.physics.mujoco_backend import MujocoBackend  # noqa: E402

POSE = [0, 1, 4, 5, 6, 7]


def _rollout(seed, steps=60):
    b = MujocoBackend()
    env = gym.make("ModoPushT-v0", obs_mode="state", action_mode="delta").unwrapped
    obs, _ = env.reset(seed=seed)
    obs = obs["state"] if isinstance(obs, dict) else obs
    pol = RandomPolicy()
    pol.reset(seed)
    S, D = [obs], []
    for _ in range(steps):
        d = to_delta(pol(S), S[-1][:2], b)
        obs, *_ = env.step(d)
        S.append(obs["state"] if isinstance(obs, dict) else obs)
        D.append(d)
    env.close()
    return np.array(S), np.array(D), b.dt * 10


def test_short_history_falls_back_to_finite_difference():
    est = LinearVelocityEstimator.load()
    S, D, dt = _rollout(0, 3)
    poses = S[:2, POSE]
    np.testing.assert_allclose(est.state(poses, D[:1]), pose_to_state(poses, dt)[-1], atol=1e-6)


def test_learned_velocity_is_closer_to_the_simulator_than_the_finite_difference():
    est = LinearVelocityEstimator.load()
    S, D, dt = _rollout(123)
    P = S[:, POSE]
    diff_err, learned_err = [], []
    for t in range(3, len(S)):
        true = S[t][VEL_IDX]
        diff_err.append(pose_to_state(P[t - 1:t + 1], dt)[-1][VEL_IDX] - true)
        learned_err.append(est.state(P[: t + 1], D[:t])[VEL_IDX] - true)
    diff_rmse = np.sqrt((np.array(diff_err)[:, :2] ** 2).mean())
    learned_rmse = np.sqrt((np.array(learned_err)[:, :2] ** 2).mean())
    assert learned_rmse < 0.5 * diff_rmse

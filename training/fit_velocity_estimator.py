# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Fit ``modo_sim/neural/velocity_estimator.json`` on MuJoCo rollouts (CPU, a few minutes).

    MUJOCO_GL=egl python training/fit_velocity_estimator.py --expert 12 --random 6 --test 6

Rollouts use the scripted planner (noise 0, 0.25, 0.5) and random actions; the test episodes are separate
planner rollouts. Prints the RMSE of the finite difference and of the fitted estimator per velocity.
"""
import argparse
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "benchmarks"))
import modo_sim  # noqa: E402,F401
from fidelity import ExpertPolicy, RandomPolicy, to_delta  # noqa: E402

from modo_sim.neural.velocity import DEFAULT_WEIGHTS, VEL_IDX, features  # noqa: E402
from modo_sim.neural.world_model import pose_to_state  # noqa: E402
from modo_sim.physics.mujoco_backend import MujocoBackend  # noqa: E402

POSE = [0, 1, 4, 5, 6, 7]
NAMES = ["pusher_vx", "pusher_vy", "t_vx", "t_vy", "t_w"]


def rollouts(n, kind, seed0, horizon, rng, b):
    out = []
    for k in range(n):
        env = gym.make("ModoPushT-v0", obs_mode="state", action_mode="delta").unwrapped
        obs, _ = env.reset(seed=seed0 + k)
        obs = obs["state"] if isinstance(obs, dict) else obs
        pol = ExpertPolicy(float(rng.choice([0.0, 0.25, 0.5]))) if kind == "expert" else RandomPolicy()
        pol.reset(seed0 + k)
        S, D = [obs], []
        for _ in range(horizon):
            d = to_delta(pol(S), S[-1][:2], b)
            obs, *_ = env.step(d)
            S.append(obs["state"] if isinstance(obs, dict) else obs)
            D.append(d)
        env.close()
        out.append((np.array(S), np.array(D)))
    return out


def design(eps, dt):
    X, Y, E = [], [], []
    for S, D in eps:
        est = pose_to_state(S[:, POSE], dt)
        for t in range(3, len(S)):
            X.append(features(est[t - 2:t + 1], D[t - 2:t]))
            Y.append(S[t][VEL_IDX])
            E.append(est[t][VEL_IDX])
    return np.array(X), np.array(Y), np.array(E)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--expert", type=int, default=12)
    p.add_argument("--random", type=int, default=6)
    p.add_argument("--test", type=int, default=6)
    p.add_argument("--horizon", type=int, default=150)
    p.add_argument("--out", type=Path, default=DEFAULT_WEIGHTS)
    a = p.parse_args()
    b, rng = MujocoBackend(), np.random.default_rng(0)
    dt = b.dt * 10
    train = rollouts(a.expert, "expert", 1000, a.horizon, rng, b) + rollouts(a.random, "random", 5000, a.horizon, rng, b)
    test = rollouts(a.test, "expert", 9000, a.horizon, rng, b)
    Xtr, Ytr, _ = design(train, dt)
    Xte, Yte, Ete = design(test, dt)
    W = np.linalg.lstsq(Xtr, Ytr, rcond=None)[0]
    rmse = {}
    for i, n in enumerate(NAMES):
        rmse[n] = {"true_std": round(float(Yte[:, i].std()), 4),
                   "finite_difference": round(float(np.sqrt(((Ete[:, i] - Yte[:, i]) ** 2).mean())), 4),
                   "learned": round(float(np.sqrt(((Xte @ W[:, i] - Yte[:, i]) ** 2).mean())), 4)}
        print(n, rmse[n])
    a.out.write_text(json.dumps({"dt": dt, "weights": W.round(6).tolist(), "test_rmse": rmse,
                                 "fit": {"expert": a.expert, "random": a.random, "test": a.test,
                                         "horizon": a.horizon}}, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()

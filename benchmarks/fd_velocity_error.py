# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""How large is the error of finite-difference velocities, measured in physics?

A world model that predicts poses gives the policies velocities by finite difference over one control step
(20 ms). This script runs episodes in MuJoCo on *training* seeds (never the benchmark's dev or test start
states), computes those finite-difference velocities from consecutive true poses, and compares them with
the simulator's own velocities. Per component (pusher vx, vy, block vx, vy, yaw rate) it reports the error's
mean, standard deviation and root mean square, and how strongly the error follows the true velocity's change
over the step (a lagged estimate has an error that tracks the acceleration).

The RMS values are what ``oracle-noisy-velocity`` adds to the true velocities as white noise: a physics oracle
whose velocity error has the same size as finite differences, but no structure. Comparing its verdicts with
``oracle`` (finite differences) and ``oracle-true-velocity`` separates the size of the error from its form.

    python benchmarks/fd_velocity_error.py --episodes 20 --out modo_sim/bench/fd_velocity_error.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

import modo_sim  # noqa: F401  (registers the tasks)
from modo_sim.data import RandomInteractionPolicy
from modo_sim.experts import PushTExpert

COMPONENTS = ("pusher_vx", "pusher_vy", "block_vx", "block_vy", "block_w")
VEL_IDX = [2, 3, 8, 9, 10]


def fd_velocities(states: np.ndarray, dt: float) -> np.ndarray:
    """Finite-difference velocities (T-1, 5) from consecutive 11-D states, as the benchmark computes them."""
    yaw = np.arctan2(states[:, 7], states[:, 6])
    v = np.empty((len(states) - 1, 5))
    v[:, 0:2] = np.diff(states[:, 0:2], axis=0) / dt
    v[:, 2:4] = np.diff(states[:, 4:6], axis=0) / dt
    v[:, 4] = np.angle(np.exp(1j * np.diff(yaw))) / dt
    return v


def episode_states(seed: int, policy: str, horizon: int, env_id: str) -> tuple[np.ndarray, float]:
    env = gym.make(env_id, obs_mode="state", max_episode_steps=horizon)
    try:
        obs, _ = env.reset(seed=seed)
        b = env.unwrapped.backend
        act = (PushTExpert(b) if policy == "expert"
               else RandomInteractionPolicy(b, np.random.default_rng(seed + 1_000_003)))
        states = [obs["state"]]
        for _ in range(horizon):
            obs, _, term, trunc, _ = env.step(act(obs))
            states.append(obs["state"])
            if term or trunc:
                break
        dt = b.dt * 10
    finally:
        env.close()
    return np.asarray(states, np.float64), dt


def measure(episodes: int, first_seed: int, horizon: int, env_id: str) -> dict:
    errs, dvs = [], []
    for k in range(episodes):
        for policy in ("expert", "random"):
            s, dt = episode_states(first_seed + k, policy, horizon, env_id)
            true_v = s[1:, VEL_IDX]
            errs.append(fd_velocities(s, dt) - true_v)
            dvs.append(np.diff(s[:, VEL_IDX], axis=0))   # change of the true velocity over the step
    e, dv = np.concatenate(errs), np.concatenate(dvs)
    out = {}
    for j, name in enumerate(COMPONENTS):
        r = float(np.corrcoef(e[:, j], dv[:, j])[0, 1]) if e[:, j].std() > 0 and dv[:, j].std() > 0 else None
        out[name] = {"mean": float(e[:, j].mean()), "std": float(e[:, j].std()),
                     "rms": float(np.sqrt((e[:, j] ** 2).mean())), "corr_with_velocity_change": r}
    return {"env_id": env_id, "episodes_per_policy": episodes, "policies": ["expert", "random"],
            "first_seed": first_seed, "horizon": horizon, "n_steps": int(len(e)),
            "units": "m/s for velocities, rad/s for block_w", "components": out,
            "command": " ".join(["python", *sys.argv])}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=20, help="episodes per policy (expert and random)")
    p.add_argument("--first-seed", type=int, default=0, help="training seeds only (the default 0 is far below 200000)")
    p.add_argument("--horizon", type=int, default=150)
    p.add_argument("--env-id", default="ModoPushT-v0")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    if a.first_seed + a.episodes > 200_000:
        p.error("use training seeds (below 200000): the dev and test start states are for scoring only")
    res = measure(a.episodes, a.first_seed, a.horizon, a.env_id)
    for name, c in res["components"].items():
        print(f"{name:10s} rms {c['rms']:.4f}  mean {c['mean']:+.4f}  corr with velocity change "
              f"{c['corr_with_velocity_change'] if c['corr_with_velocity_change'] is None else round(c['corr_with_velocity_change'], 2)}")
    if a.out:
        a.out.write_text(json.dumps(res, indent=2) + "\n")
        print("wrote", a.out)


if __name__ == "__main__":
    main()

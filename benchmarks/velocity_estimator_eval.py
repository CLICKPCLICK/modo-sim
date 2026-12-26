# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""How well do velocity estimators recover MuJoCo's true velocities from poses alone?

    python benchmarks/velocity_estimator_eval.py --seeds 10 --horizon 150 --out velocity_eval.json

Scripted (planner at noise 0, 0.25, 0.5) and random policies run in MuJoCo from dev start states (200000 on).
Each estimator gets the recorded pose history and executed delta actions, exactly what a policy inside a world
model would get, and its velocities at every step are compared with the simulator's: pusher (vx, vy), block (vx,
vy) and the block's yaw rate. The root-mean-square errors are reported over all steps and over the steps just
after a contact change (the pusher starts or stops touching the block, and the ``--after-contact`` steps after
that), where finite differences are worst.

Estimators: ``diff`` (one-step finite difference, the benchmark's default), ``learned``
(``LinearVelocityEstimator``), ``sg`` (Savitzky-Golay, window 3, degree 2) and ``kalman`` (constant-velocity
Kalman filter).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import gymnasium as gym
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import modo_sim  # noqa: E402,F401
from modo_sim.bench.fidelity import make_policy, to_delta  # noqa: E402
from modo_sim.neural.velocity import (  # noqa: E402
    VEL_IDX, KalmanVelocityEstimator, LinearVelocityEstimator, SavitzkyGolayVelocityEstimator,
)
from modo_sim.neural.world_model import pose_to_state  # noqa: E402

POSE = [0, 1, 4, 5, 6, 7]
GROUPS = {"pusher": [0, 1], "block": [2, 3], "yaw_rate": [4]}


def _touching(env) -> bool:
    m, d = env.backend.model, env.backend.data
    tb, pb = (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("t_block", "pusher"))
    for i in range(d.ncon):
        b1, b2 = m.geom_bodyid[d.contact[i].geom1], m.geom_bodyid[d.contact[i].geom2]
        if {b1, b2} == {tb, pb}:
            return True
    return False


def rollout(spec: tuple, seed: int, horizon: int, env_id: str = "ModoPushT-v0"):
    """True states (T+1, 11), executed deltas (T, 2) and pusher-block contact flags (T+1,) of one episode."""
    pol = make_policy(spec)
    env = gym.make(env_id, obs_mode="state", action_mode="delta").unwrapped
    obs, _ = env.reset(seed=seed)
    pol.reset(seed)
    S, D, C = [obs["state"]], [], [_touching(env)]
    for _ in range(horizon):
        d = to_delta(pol(S), S[-1][:2], env.backend)
        obs, *_ = env.step(d)
        S.append(obs["state"])
        D.append(np.asarray(d, np.float32))
        C.append(_touching(env))
    dt = env.backend.dt * 10
    env.close()
    return np.array(S), np.array(D), np.array(C), dt


def estimators(dt: float) -> dict:
    lin = LinearVelocityEstimator.load()
    return {"diff": lambda P, D: pose_to_state(np.asarray(P[-2:], np.float32), dt)[-1],
            "learned": lambda P, D: lin.state(P, D),
            "sg": SavitzkyGolayVelocityEstimator(dt).state,
            "kalman": KalmanVelocityEstimator(dt).state}


def evaluate(specs: list[tuple], seeds: list[int], horizon: int, after_contact: int = 3) -> dict:
    """RMSE per estimator and velocity group, over all steps and just after contact changes."""
    err = {}       # name -> list of (squared error (5,), after-contact flag)
    for spec in specs:
        for seed in seeds:
            S, D, C, dt = rollout(spec, seed, horizon)
            P = S[:, POSE]
            change = np.zeros(len(C), bool)
            change[1:] = C[1:] != C[:-1]
            near = np.convolve(change.astype(int), np.ones(after_contact + 1, int))[:len(C)] > 0
            for name, est in estimators(dt).items():
                for t in range(1, len(S)):
                    v = est(P[:t + 1], D[:t])[VEL_IDX]
                    err.setdefault(name, []).append(((v - S[t, VEL_IDX]) ** 2, bool(near[t])))
    out = {}
    for name, rows in err.items():
        sq = np.array([r[0] for r in rows])
        nr = np.array([r[1] for r in rows])
        out[name] = {"all": {g: float(np.sqrt(sq[:, i].mean())) for g, i in GROUPS.items()},
                     "after_contact_change": ({g: float(np.sqrt(sq[nr][:, i].mean())) for g, i in GROUPS.items()}
                                              if nr.any() else None),
                     "steps": int(len(rows)), "steps_after_contact_change": int(nr.sum())}
    return out


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--first-seed", type=int, default=200_000)
    p.add_argument("--horizon", type=int, default=150)
    p.add_argument("--after-contact", type=int, default=3)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)
    specs = [("expert", 0.0), ("expert", 0.25), ("expert", 0.5), ("random",)]
    res = evaluate(specs, list(range(a.first_seed, a.first_seed + a.seeds)), a.horizon, a.after_contact)
    print(f"{'estimator':10s} {'pusher':>9s} {'block':>9s} {'yaw rate':>9s} | after contact change")
    for name, r in res.items():
        ac = r["after_contact_change"] or {g: float("nan") for g in GROUPS}
        print(f"{name:10s} " + " ".join(f"{r['all'][g]:9.4f}" for g in GROUPS) + " | "
              + " ".join(f"{ac[g]:9.4f}" for g in GROUPS))
    if a.out:
        a.out.write_text(json.dumps({"setting": vars(a) | {"out": str(a.out)}, "policies": [list(s) for s in specs],
                                     "rmse": res}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

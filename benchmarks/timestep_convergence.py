"""Time-step convergence of the physics ground truth.

The benchmark's ground truth uses a 2 ms MuJoCo step with 10 substeps per 20 ms control step. If the
outcomes depended strongly on that choice, a world model's error would partly reflect integration error.
This script records fixed action sequences at the nominal setting (the scripted planner at noise 0 and the
random policy, delta actions, dev start states). It then replays each sequence open-loop with the time step
divided by each factor (default 1, 2 and 4) and the substeps multiplied by the same factor, so control stays
at 20 ms. For each factor it reports the final block position and yaw differences against the nominal
replay, the final coverage difference and how often success (coverage >= 0.95) agrees. Factor 1 reproduces
the environment exactly (tested). No scene file changes.

    python benchmarks/timestep_convergence.py --seeds 10 --horizon 150 --factors 1 2 4 --out timestep.json

Output JSON::

    {"seeds": [...], "horizon": int, "nominal_timestep": float, "nominal_substeps": int,
     "factors": [{"factor": int, "timestep": float, "substeps": int,
                  "block_pos_err_cm": {"mean", "max"}, "block_yaw_err_deg": {"mean", "max"},
                  "coverage_err": {"mean", "max"}, "success_agreement": float, "n_episodes": int,
                  "block_pos_err_cm_vs_finest": {"mean", "max"}}, ...]}

The errors are against the nominal replay. ``block_pos_err_cm_vs_finest`` compares each factor with the
finest one: if the integration converges, it shrinks as the factor grows.

Copyright 2026 Priyanshu Yadav. Apache-2.0.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

import modo_sim  # noqa: F401  registers the environments
from modo_sim.bench.policies import make_policy, to_delta
from modo_sim.bench.protocol import reset_policy

POLICIES = (("expert", 0.0), ("random",))


def make_env(env_id: str = "ModoPushT-v0", factor: int = 1):
    """State-only env with the time step divided and the substeps multiplied by ``factor``."""
    env = gym.make(env_id, obs_mode="state", action_mode="delta").unwrapped
    if factor != 1:
        env.backend.model.opt.timestep = env.backend.model.opt.timestep / factor
        env.n_substeps = env.n_substeps * factor
    return env


def record(spec: tuple, seed: int, horizon: int, env_id: str = "ModoPushT-v0") -> tuple[np.ndarray, np.ndarray]:
    """Delta actions (T, 2) of a policy at the nominal setting, and the states it produced (T+1, 11)."""
    env = make_env(env_id)
    pol = make_policy(spec)
    obs, _ = env.reset(seed=seed)
    reset_policy(pol, seed)
    S, A = [obs["state"]], []
    for _ in range(horizon):
        d = to_delta(pol(S), S[-1][:2], env.backend)
        obs, *_ = env.step(d)
        S.append(obs["state"])
        A.append(d)
    env.close()
    return np.array(A), np.array(S)


def replay(actions: np.ndarray, seed: int, factor: int, env_id: str = "ModoPushT-v0") -> tuple[np.ndarray, float]:
    """Final state and final coverage of an open-loop replay at ``factor``."""
    env = make_env(env_id, factor)
    obs, info = env.reset(seed=seed)
    for a in actions:
        obs, _, _, _, info = env.step(np.asarray(a, np.float32))
    env.close()
    return np.asarray(obs["state"], np.float64), float(info["coverage"])


def _stat(v) -> dict:
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "max": float(v.max())}


def convergence(seeds, horizon: int = 150, factors=(1, 2, 4), env_id: str = "ModoPushT-v0") -> dict:
    """The output JSON of the module docstring."""
    nominal = make_env(env_id)
    ts, ns = float(nominal.backend.model.opt.timestep), int(nominal.n_substeps)
    nominal.close()
    episodes = [(spec, s, record(spec, s, horizon, env_id)[0]) for spec in POLICIES for s in seeds]
    base = {(spec, s): replay(a, s, 1, env_id) for spec, s, a in episodes}
    runs = {f: {(spec, s): replay(a, s, f, env_id) for spec, s, a in episodes} for f in factors}
    finest = max(factors)
    out = []
    for f in factors:
        pos, yaw, cov, agree, pos_fine = [], [], [], [], []
        for spec, s, a in episodes:
            st, c = runs[f][(spec, s)]
            st0, c0 = base[(spec, s)]
            pos_fine.append(np.linalg.norm(st[4:6] - runs[finest][(spec, s)][0][4:6]) * 100)
            pos.append(np.linalg.norm(st[4:6] - st0[4:6]) * 100)
            dyaw = np.arctan2(st[7], st[6]) - np.arctan2(st0[7], st0[6])
            yaw.append(abs(np.degrees(np.angle(np.exp(1j * dyaw)))))
            cov.append(abs(c - c0))
            agree.append((c >= 0.95) == (c0 >= 0.95))
        out.append({"factor": int(f), "timestep": ts / f, "substeps": ns * f, "block_pos_err_cm": _stat(pos),
                    "block_yaw_err_deg": _stat(yaw), "coverage_err": _stat(cov),
                    "success_agreement": float(np.mean(agree)), "n_episodes": len(episodes),
                    "block_pos_err_cm_vs_finest": _stat(pos_fine)})
    return {"seeds": [int(s) for s in seeds], "horizon": int(horizon), "nominal_timestep": ts,
            "nominal_substeps": ns, "factors": out}


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--first-seed", type=int, default=200_000)
    p.add_argument("--horizon", type=int, default=150)
    p.add_argument("--factors", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--env-id", default="ModoPushT-v0")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)
    res = convergence(range(a.first_seed, a.first_seed + a.seeds), a.horizon, a.factors, a.env_id)
    print(f"nominal step {res['nominal_timestep'] * 1000:.2f} ms x {res['nominal_substeps']} substeps")
    print(" factor  step ms  block pos cm (mean/max)  yaw deg (mean/max)  coverage (mean/max)  success agree  "
          "vs finest cm")
    for r in res["factors"]:
        print(f" {r['factor']:6d}  {r['timestep'] * 1000:6.3f}   {r['block_pos_err_cm']['mean']:6.3f} / "
              f"{r['block_pos_err_cm']['max']:6.3f}        {r['block_yaw_err_deg']['mean']:6.2f} / "
              f"{r['block_yaw_err_deg']['max']:6.2f}     {r['coverage_err']['mean']:.3f} / {r['coverage_err']['max']:.3f}"
              f"        {r['success_agreement']:.2f}           {r['block_pos_err_cm_vs_finest']['mean']:.3f}")
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

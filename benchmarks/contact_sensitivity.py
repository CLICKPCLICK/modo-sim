"""Contact parameter sensitivity: how friction and solver settings change trajectories and outcomes.

Modo's contact parameters were chosen once. This script perturbs one parameter at a time on the loaded model
(the scene files are not changed). It runs the scripted planner (noise 0, closed loop) and the random policy
from fixed dev start states, and reports the change in final block pose and in success rate relative to the
nominal model. The parameters and default grids are:

* ``friction``: sliding friction of every geom, scaled by 0.5, 0.75, 1.25 and 1.5;
* ``solref``: the contact time constant (``geom_solref[:, 0]``, 0.02 s nominal), scaled by 0.5 and 2;
* ``solimp``: the impedance at zero penetration (``geom_solimp[:, 0]``), set to 0.8 and 0.95;
* ``cone``: the friction cone, elliptic instead of pyramidal;
* ``iterations``: solver iterations, 10 and 50 instead of 100.

The planner plans on its own nominal model while acting in the perturbed one, so it adapts in closed loop as
it would to an unmodelled physics change.

    python benchmarks/contact_sensitivity.py --seeds 10 --horizon 150 --out contact_sensitivity.json

Output JSON::

    {"seeds": [...], "horizon": int, "policies": [...],
     "nominal": {policy: {"success_rate": float}},
     "perturbations": [{"param": str, "value": str, "policy": str, "success_rate": float,
                        "success_rate_change": float, "block_pos_change_cm": {"mean", "max"},
                        "block_yaw_change_deg": {"mean", "max"}}, ...]}

Copyright 2026 Priyanshu Yadav. Apache-2.0.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

import modo_sim  # noqa: F401  registers the environments
from modo_sim.bench.policies import make_policy, to_delta
from modo_sim.bench.protocol import reset_policy

POLICIES = (("expert", 0.0), ("random",))


def _scale(field: str, col: int, f: float):
    def apply(m):
        getattr(m, field)[:, col] *= f
    return apply


def _set(field: str, col: int, v: float):
    def apply(m):
        getattr(m, field)[:, col] = v
    return apply


def _opt(name: str, v):
    def apply(m):
        setattr(m.opt, name, v)
    return apply


GRID: dict[str, list[tuple[str, object]]] = {
    "friction": [(f"x{f:g}", _scale("geom_friction", 0, f)) for f in (0.5, 0.75, 1.25, 1.5)],
    "solref": [(f"x{f:g}", _scale("geom_solref", 0, f)) for f in (0.5, 2.0)],
    "solimp": [(f"dmin={v:g}", _set("geom_solimp", 0, v)) for v in (0.8, 0.95)],
    "cone": [("elliptic", _opt("cone", int(mujoco.mjtCone.mjCONE_ELLIPTIC)))],
    "iterations": [(str(v), _opt("iterations", v)) for v in (10, 50)],
}


def rollout(spec: tuple, seed: int, horizon: int, perturb=None, env_id: str = "ModoPushT-v0") -> tuple[np.ndarray, float]:
    """Final state and final coverage of one closed-loop episode with ``perturb(model)`` applied."""
    env = gym.make(env_id, obs_mode="state", action_mode="delta").unwrapped
    if perturb is not None:
        perturb(env.backend.model)
    pol = make_policy(spec)
    obs, info = env.reset(seed=seed)
    reset_policy(pol, seed)
    S = [obs["state"]]
    for _ in range(horizon):
        obs, _, _, _, info = env.step(to_delta(pol(S), S[-1][:2], env.backend))
        S.append(obs["state"])
    env.close()
    return np.asarray(S[-1], np.float64), float(info["coverage"])


def _name(spec) -> str:
    return f"expert_eps{spec[1]:g}" if spec[0] == "expert" else spec[0]


def _stat(v) -> dict:
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "max": float(v.max())}


def sensitivity(seeds, horizon: int = 150, params=None, env_id: str = "ModoPushT-v0") -> dict:
    """The output JSON of the module docstring. ``params`` maps a name to a list of (label, perturb)."""
    params = GRID if params is None else params
    seeds = [int(s) for s in seeds]
    nominal = {(_name(p), s): rollout(p, s, horizon, None, env_id) for p in POLICIES for s in seeds}
    out = {"seeds": seeds, "horizon": int(horizon), "policies": [_name(p) for p in POLICIES],
           "nominal": {_name(p): {"success_rate": float(np.mean([nominal[(_name(p), s)][1] >= 0.95 for s in seeds]))}
                       for p in POLICIES},
           "perturbations": []}
    for param, values in params.items():
        for label, perturb in values:
            for p in POLICIES:
                pos, yaw, succ = [], [], []
                for s in seeds:
                    st, c = rollout(p, s, horizon, perturb, env_id)
                    st0 = nominal[(_name(p), s)][0]
                    pos.append(np.linalg.norm(st[4:6] - st0[4:6]) * 100)
                    d = np.arctan2(st[7], st[6]) - np.arctan2(st0[7], st0[6])
                    yaw.append(abs(np.degrees(np.angle(np.exp(1j * d)))))
                    succ.append(c >= 0.95)
                rate = float(np.mean(succ))
                out["perturbations"].append({
                    "param": param, "value": label, "policy": _name(p), "success_rate": rate,
                    "success_rate_change": rate - out["nominal"][_name(p)]["success_rate"],
                    "block_pos_change_cm": _stat(pos), "block_yaw_change_deg": _stat(yaw)})
    return out


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--first-seed", type=int, default=200_000)
    p.add_argument("--horizon", type=int, default=150)
    p.add_argument("--params", nargs="*", default=list(GRID), choices=list(GRID))
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)
    res = sensitivity(range(a.first_seed, a.first_seed + a.seeds), a.horizon, {k: GRID[k] for k in a.params})
    print("nominal success: " + ", ".join(f"{k} {v['success_rate']:.2f}" for k, v in res["nominal"].items()))
    print(f"{'param':10s} {'value':10s} {'policy':12s} success (change)  block cm mean/max  yaw deg mean/max")
    for r in res["perturbations"]:
        print(f"{r['param']:10s} {r['value']:10s} {r['policy']:12s} {r['success_rate']:.2f} ({r['success_rate_change']:+.2f})"
              f"     {r['block_pos_change_cm']['mean']:5.2f} / {r['block_pos_change_cm']['max']:5.2f}"
              f"     {r['block_yaw_change_deg']['mean']:5.1f} / {r['block_yaw_change_deg']['max']:5.1f}")
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

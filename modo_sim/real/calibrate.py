# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""``modo-calibrate``: fit the simulator's friction to real pushes and report the held-out error (issue #409).

"Why trust the simulator?" gets a number: replay each real push in MuJoCo from its real start with its logged
pusher motion, fit the block's friction so that the simulated final pose matches the real one, and report the
error on pushes the fit never saw, next to the spread of repeated real pushes (the floor no simulator can beat).

    modo-calibrate --source path/to/records --out calibration.json
    modo-calibrate --source path/to/records --params sliding torsional contact --env-id ModoPushL-v0

Parameters (``--params``), each fitted as a factor on the scene's own value:

* ``sliding``: the block's planar sliding friction (``frictionloss`` of its x and y joints);
* ``torsional``: its turning friction (``frictionloss`` of its yaw joint);
* ``contact``: the pusher-block contact friction coefficient (``friction[0]`` of the block and pusher geoms).

The block is whatever the task's scene has: any planar pushing task with ``t_x``, ``t_y`` and ``t_yaw`` joints
(Push-T, Push-L, Push-U, pushing tasks from a mesh), so rectangular and polygonal objects work alike.

The fit minimises the mean final-pose error (position in metres plus ``yaw_weight`` x yaw error in radians) over
the training pushes with Nelder-Mead in log space. Pushes are split into training and held-out sets by a fixed
rule (``split``). Episodes come in the common real-episode format (``modo_sim.real.records``) with
``start_state`` (``t_pose``, ``pusher_xy``), actions and ``final_pose`` in Modo's table frame. Repeats are
episodes with the same ``start_state_id`` and ``policy_id``; their spread is the median distance of their real
final positions from the group mean.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Callable, Sequence

import numpy as np

PARAMS = ("sliding", "torsional", "contact")
DEFAULT_PARAMS = ("sliding", "torsional")
BLOCK_JOINTS = {"sliding": ("t_x", "t_y"), "torsional": ("t_yaw",)}


# ------------------------------------------------------------------------------------------------ the scene
class Scene:
    """A Push task's MuJoCo scene whose friction can be scaled, with its default values kept."""

    def __init__(self, env_id: str = "ModoPushT-v0") -> None:
        import gymnasium as gym
        import mujoco

        import modo_sim  # noqa: F401  (registers the tasks)

        self.env = gym.make(env_id, obs_mode="state")
        self.env.reset(seed=0)
        self.backend: Any = self.env.unwrapped.backend  # type: ignore[attr-defined]
        m = self.backend.model
        self._dofs: dict[str, list[int]] = {}
        for key, joints in BLOCK_JOINTS.items():
            ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in joints]
            if min(ids) < 0:
                raise ValueError(f"{env_id}: the scene has no block joints {joints}; calibration needs a planar push "
                                 "task")
            self._dofs[key] = [int(m.jnt_dofadr[i]) for i in ids]
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(m.ngeom)]
        self._contact_geoms = [g for g, n in enumerate(names) if n.startswith("t_block") or n.startswith("pusher")]
        self.default = {"sliding": m.dof_frictionloss[self._dofs["sliding"]].copy(),
                        "torsional": m.dof_frictionloss[self._dofs["torsional"]].copy(),
                        "contact": m.geom_friction[self._contact_geoms, 0].copy()}

    def set_factors(self, factors: dict[str, float]) -> None:
        m = self.backend.model
        for key in ("sliding", "torsional"):
            m.dof_frictionloss[self._dofs[key]] = self.default[key] * float(factors.get(key, 1.0))
        m.geom_friction[self._contact_geoms, 0] = self.default["contact"] * float(factors.get("contact", 1.0))
        if getattr(self.backend, "friction_patches", None):   # keep patch scaling consistent with the new base
            self.backend._patch_base = m.dof_frictionloss[self.backend._patch_dofs].copy()

    def values(self, factors: dict[str, float]) -> dict[str, list[float]]:
        """The absolute parameter values that ``factors`` give."""
        return {k: (self.default[k] * float(factors.get(k, 1.0))).round(6).tolist() for k in PARAMS}

    def replay(self, start: Sequence[float], actions: np.ndarray) -> np.ndarray:
        """Final block pose (x, y, yaw) after replaying ``actions`` (Modo delta actions) from ``start``."""
        self.env.reset(seed=0)
        self.backend.set_start_pose(*start)
        for a in actions:
            self.env.step(np.asarray(a, np.float32))
        xy, yaw, _ = self.backend.get_t_block_state()
        return np.array([xy[0], xy[1], yaw], float)

    def close(self) -> None:
        self.env.close()


# ------------------------------------------------------------------------------------------------ fitting
def nelder_mead(f: Callable[[np.ndarray], float], x0: np.ndarray, step: float = 0.5, max_evals: int = 120,
                tol: float = 1e-4) -> tuple[np.ndarray, float, int]:
    """Minimise ``f`` from ``x0`` (plain Nelder-Mead; NumPy only). Returns (x, f(x), evaluations)."""
    n = len(x0)
    pts = [np.asarray(x0, float)] + [np.asarray(x0, float) + step * np.eye(n)[i] for i in range(n)]
    vals = [f(p) for p in pts]
    evals = len(pts)
    while evals < max_evals:
        order = np.argsort(vals)
        pts, vals = [pts[i] for i in order], [vals[i] for i in order]
        if abs(vals[-1] - vals[0]) < tol * (abs(vals[0]) + 1e-12):
            break
        c = np.mean(pts[:-1], axis=0)
        xr = c + (c - pts[-1])
        fr = f(xr)
        evals += 1
        if fr < vals[0]:
            xe = c + 2 * (c - pts[-1])
            fe = f(xe)
            evals += 1
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = c + 0.5 * (pts[-1] - c)
            fc = f(xc)
            evals += 1
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:   # shrink towards the best point
                pts = [pts[0]] + [pts[0] + 0.5 * (p - pts[0]) for p in pts[1:]]
                vals = [vals[0]] + [f(p) for p in pts[1:]]
                evals += n
    i = int(np.argmin(vals))
    return pts[i], float(vals[i]), evals


def _push(ep, units: str, steps_per_action: int) -> tuple[tuple, np.ndarray, np.ndarray]:
    from modo_sim.bench.real_eval import _start, modo_actions

    if ep.final_pose is None:
        raise ValueError(f"{ep.episode_id}: needs final_pose (x, y, yaw) to be calibrated against")
    return _start(ep), modo_actions(ep.actions, units, steps_per_action), np.asarray(ep.final_pose[:3], float)


def pose_errors(pred: np.ndarray, real: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Position error (m) and absolute yaw error (rad, wrapped) per push."""
    pos = np.hypot(pred[:, 0] - real[:, 0], pred[:, 1] - real[:, 1])
    yaw = np.abs((pred[:, 2] - real[:, 2] + np.pi) % (2 * np.pi) - np.pi)
    return pos, yaw


def split(n: int, heldout_fraction: float = 0.3, seed: int = 0) -> tuple[list[int], list[int]]:
    """Training and held-out indices: a fixed random permutation, the last ``heldout_fraction`` held out."""
    perm = np.random.default_rng(seed).permutation(n)
    k = max(1, int(round(n * heldout_fraction))) if n > 1 else 0
    return sorted(perm[:n - k].tolist()), sorted(perm[n - k:].tolist())


def repeat_spread(episodes: Sequence) -> dict[str, Any] | None:
    """Median distance (m) of repeated real pushes' final positions from their group mean, or None."""
    groups: dict[tuple, list[np.ndarray]] = {}
    for e in episodes:
        if e.start_state_id is not None and e.final_pose is not None:
            groups.setdefault((e.policy_id, e.start_state_id), []).append(np.asarray(e.final_pose[:2], float))
    d = [np.hypot(*(p - np.mean(g, axis=0))) for g in groups.values() if len(g) > 1 for p in g]
    if not d:
        return None
    return {"groups": sum(len(g) > 1 for g in groups.values()), "pushes": len(d),
            "pos_cm_median": round(float(np.median(d)) * 100, 3)}


def _summary(pos: np.ndarray, yaw: np.ndarray) -> dict[str, float]:
    return {"pos_cm_median": round(float(np.median(pos)) * 100, 3), "pos_cm_mean": round(float(np.mean(pos)) * 100, 3),
            "yaw_deg_median": round(math.degrees(float(np.median(yaw))), 3)}


def calibrate(episodes: Sequence, params: Sequence[str] = DEFAULT_PARAMS, env_id: str = "ModoPushT-v0",
              units: str = "modo", steps_per_action: int = 1, heldout_fraction: float = 0.3, seed: int = 0,
              yaw_weight: float = 0.05, max_evals: int = 120, verbose: bool = False) -> dict[str, Any]:
    """Fit friction factors to ``episodes`` and report held-out errors (see the module docstring)."""
    params = list(params)
    bad = [p for p in params if p not in PARAMS]
    if bad or not params:
        raise ValueError(f"unknown parameters {bad}; choose from {PARAMS}")
    eps = list(episodes)
    pushes = [_push(e, units, steps_per_action) for e in eps]
    train, held = split(len(pushes), heldout_fraction, seed)
    if not train:
        raise ValueError("need at least one push to fit")
    real = np.stack([p[2] for p in pushes])
    scene = Scene(env_id)
    try:
        def predict(factors: dict[str, float], idx: list[int]) -> np.ndarray:
            scene.set_factors(factors)
            return np.stack([scene.replay(pushes[i][0], pushes[i][1]) for i in idx])

        def loss(x: np.ndarray) -> float:
            pos, yaw = pose_errors(predict(dict(zip(params, np.exp(x))), train), real[train])
            v = float(np.mean(pos + yaw_weight * yaw))
            if verbose:
                print(f"  {dict(zip(params, np.exp(x).round(4)))} loss {v:.5f}", flush=True)
            return v

        x, best, evals = nelder_mead(loss, np.zeros(len(params)), max_evals=max_evals)
        fitted = {p: float(v) for p, v in zip(params, np.exp(x))}
        out: dict[str, Any] = {
            "kind": "modo_calibration", "result_version": 1, "env_id": env_id, "params": params,
            "factors": {p: round(v, 5) for p, v in fitted.items()}, "values_default": scene.values({}),
            "values_fitted": scene.values(fitted), "loss_train": best, "evaluations": evals,
            "yaw_weight": yaw_weight, "pushes": len(pushes), "train": len(train), "heldout": len(held),
            "split": {"rule": "fixed permutation", "seed": seed, "heldout_fraction": heldout_fraction},
            "action_units": units, "steps_per_action": steps_per_action}
        for name, idx in (("train", train), ("heldout", held)):
            if not idx:
                continue
            out[f"error_{name}"] = {
                "default": _summary(*pose_errors(predict({}, idx), real[idx])),
                "fitted": _summary(*pose_errors(predict(fitted, idx), real[idx]))}
        out["real_repeat_spread"] = repeat_spread(eps)
    finally:
        scene.close()
    return out


def main(argv: list[str] | None = None) -> int:
    from modo_sim.real.records import read_episodes

    p = argparse.ArgumentParser(prog="modo-calibrate", description=__doc__.splitlines()[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="Parameters: " + ", ".join(PARAMS) + ". See modo_sim.real.calibrate.")
    p.add_argument("--source", required=True, type=Path, help="records folder (modo_sim.real.records)")
    p.add_argument("--params", nargs="+", choices=PARAMS, default=list(DEFAULT_PARAMS))
    p.add_argument("--env-id", default="ModoPushT-v0", help="planar pushing task whose block is calibrated")
    p.add_argument("--action-units", choices=["modo", "metres"], default="modo")
    p.add_argument("--steps-per-action", type=int, default=1)
    p.add_argument("--heldout-fraction", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=0, help="seed of the train/held-out split")
    p.add_argument("--max-evals", type=int, default=120)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args(argv)
    if not (a.source / "index.json").is_file():
        p.error(f"{a.source} is not a records folder (no index.json)")
    try:
        res = calibrate(read_episodes(a.source), a.params, a.env_id, a.action_units, a.steps_per_action,
                        a.heldout_fraction, a.seed, max_evals=a.max_evals, verbose=a.verbose)
    except ValueError as e:
        print(f"modo-calibrate: {e}", file=sys.stderr)
        return 2
    print(f"fitted factors {res['factors']} on {res['train']} pushes ({res['evaluations']} evaluations)")
    if "error_heldout" in res:
        h = res["error_heldout"]
        print(f"held-out final position error, median: default {h['default']['pos_cm_median']} cm, "
              f"fitted {h['fitted']['pos_cm_median']} cm ({res['heldout']} pushes)")
    spread = res["real_repeat_spread"]
    print("real repeat-push spread: " + (f"{spread['pos_cm_median']} cm median" if spread else "no repeats in the source"))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Chaos map: which start states does physics itself not decide?

For each start state and policy, run the episode once as drawn and ``--copies`` more times with the
T block moved by at most ``--radius`` metres and turned by at most ``--yaw`` degrees (sub-millimetre:
far below any camera or world model's resolution). If the copies end in different outcomes, the start
state is chaotic: no evaluator, however good, can say in advance how that episode ends, so a world
model's verdict there cannot be judged right or wrong.

Per start state the output gives the spread of final coverage, the success rate over the copies and
whether success flips. The summary gives, per policy, the share of start states whose success flips and
the mean coverage spread; these are the noise floor for per-episode verdicts (kappa, false pass/fail).

    python benchmarks/chaos_map.py --expert-eps 0 --policies ckpt.pt --seeds 30 --out chaos.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import modo_sim  # noqa: E402,F401  (registers the environments)
from modo_sim.bench.fidelity import SUCCESS_COVERAGE, make_policy, to_delta  # noqa: E402
from modo_sim.bench.splits import resolve_first_seed  # noqa: E402


def run_copy(policy, seed: int, horizon: int, offset: np.ndarray, env_id: str = "ModoPushT-v0") -> float:
    """Final coverage of one episode whose T block starts moved by ``offset`` = (dx, dy, dyaw)."""
    env = gym.make(env_id, obs_mode="state", action_mode="delta").unwrapped
    env.reset(seed=seed)
    b = env.backend
    q = b._qpos_idx
    b.data.qpos[q["t_x"]] += offset[0]
    b.data.qpos[q["t_y"]] += offset[1]
    b.data.qpos[q["t_yaw"]] += offset[2]
    mujoco.mj_forward(b.model, b.data)
    obs = env._get_obs()
    policy.reset(seed)
    states = [obs["state"]]
    cov = 0.0
    for _ in range(horizon):
        a = policy(states)
        obs, _, _, _, info = env.step(to_delta(a, states[-1][:2], b))
        states.append(obs["state"])
        cov = float(info["coverage"])
    env.close()
    return cov


def offsets(seed: int, copies: int, radius: float, yaw_deg: float) -> np.ndarray:
    rng = np.random.default_rng(50_000 + seed)
    r = radius * np.sqrt(rng.random(copies))
    th = rng.uniform(0, 2 * np.pi, copies)
    yaw = np.deg2rad(rng.uniform(-yaw_deg, yaw_deg, copies))
    return np.vstack([np.zeros(3), np.stack([r * np.cos(th), r * np.sin(th), yaw], 1)])


def _planner_scene(env_id: str):
    """The scene the scripted planners plan on: the task's own (without it they plan on plain Push-T)."""
    from modo_sim.env import scene_path

    return scene_path(env_id)


def _seed_job(args) -> tuple[int, list[float]]:
    spec, seed, horizon, copies, radius, yaw_deg, env_id = args
    pol = make_policy(spec, _planner_scene(env_id))
    return seed, [run_copy(pol, seed, horizon, o, env_id) for o in offsets(seed, copies, radius, yaw_deg)]


def chaos_map(specs, seeds: int, first_seed: int, horizon: int, copies: int, radius: float, yaw_deg: float,
              env_id: str = "ModoPushT-v0", workers: int = 1) -> dict:
    out = {"policies": []}
    for spec in specs:
        pol = make_policy(spec, _planner_scene(env_id))
        per_seed = []
        t0 = time.time()
        jobs = [(spec, sd, horizon, copies, radius, yaw_deg, env_id) for sd in range(first_seed, first_seed + seeds)]
        if workers > 1:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(workers) as ex:
                results = dict(ex.map(_seed_job, jobs))
        else:
            results = dict(map(_seed_job, jobs))
        for seed in range(first_seed, first_seed + seeds):
            covs = results[seed]
            succ = [c >= SUCCESS_COVERAGE for c in covs]
            per_seed.append({"seed": seed, "coverage": covs, "coverage_spread": float(np.max(covs) - np.min(covs)),
                             "success_rate": float(np.mean(succ)), "success_flips": bool(0 < sum(succ) < len(succ))})
        flips = [s["success_flips"] for s in per_seed]
        spread = [s["coverage_spread"] for s in per_seed]
        row = {"policy": pol.name, "per_seed": per_seed, "flip_rate": float(np.mean(flips)),
               "mean_coverage_spread": float(np.mean(spread)), "median_coverage_spread": float(np.median(spread)),
               "share_spread_over_0.1": float(np.mean(np.array(spread) > 0.1)), "minutes": (time.time() - t0) / 60}
        print(f"{pol.name:28s} flip rate {row['flip_rate']:.2f}  coverage spread mean {row['mean_coverage_spread']:.3f} "
              f"median {row['median_coverage_spread']:.3f}  ({row['minutes']:.1f} min)", flush=True)
        out["policies"].append(row)
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--policies", nargs="*", default=[], help="Diffusion Policy checkpoints.")
    p.add_argument("--expert-eps", type=float, nargs="*", default=[], help="Scripted expert at these noise levels.")
    p.add_argument("--cem-eps", type=float, nargs="*", default=[], help="Held-out CEM planner at these noise levels.")
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--first-seed", type=int, default=200_000)
    p.add_argument("--split", choices=["dev", "test"], default=None,
                   help="dev or the locked test start states (needs --log-test-use). Without it, --first-seed decides.")
    p.add_argument("--log-test-use", default=None, help="Why the locked test start states are opened (logged).")
    p.add_argument("--horizon", type=int, default=150)
    p.add_argument("--copies", type=int, default=8, help="Perturbed copies per start state (plus the original).")
    p.add_argument("--radius", type=float, default=5e-4, help="Largest block shift, metres (default 0.5 mm).")
    p.add_argument("--yaw", type=float, default=0.1, help="Largest block turn, degrees.")
    p.add_argument("--env-id", default="ModoPushT-v0")
    p.add_argument("--workers", type=int, default=1, help="Start states run in parallel processes.")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    first = resolve_first_seed(a.split, a.first_seed, a.log_test_use, label=str(a.out), n_seeds=a.seeds)
    specs = [("dp", c) for c in a.policies] + [("expert", e) for e in a.expert_eps] + [("cem", e) for e in a.cem_eps]
    res = chaos_map(specs, a.seeds, first, a.horizon, a.copies, a.radius, a.yaw, a.env_id, a.workers)
    res.update({"seeds": a.seeds, "first_seed": first, "split": a.split, "horizon": a.horizon, "copies": a.copies,
                "radius_m": a.radius, "yaw_deg": a.yaw, "workers": a.workers,
                "planner_scene": str(_planner_scene(a.env_id)), "env_id": a.env_id, "mujoco_version": mujoco.__version__,
                "command": " ".join(sys.argv)})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

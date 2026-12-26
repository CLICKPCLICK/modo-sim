# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Fix the insertion task's verdict threshold on training seeds, before any benchmark run.

The Fidelity Benchmark scores episodes by final coverage of the target pose and calls an episode a pass at a
coverage threshold (0.95 on Push-T). On ``ModoInsert-v0`` the target is the fully inserted pose, and the T's bar
stops on the funnel before full overlap, so a successful insertion (``info["is_success"]``: the stem at least
5 cm into the slot) ends below 0.95 coverage. This script runs the insertion task's policy families on
*training* seeds (never the dev or test start states) for the benchmark horizon, records each episode's final
coverage and whether it ended inserted, and picks the coverage threshold whose pass/fail agrees best with
insertion (highest Cohen's kappa; ties go to the higher threshold). The threshold is then fixed in
``modo_sim.bench.metrics.TASK_SUCCESS_COVERAGE``.

    python benchmarks/insert_success_threshold.py --episodes 60 --out research/results/analysis/insert_success_threshold.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

import modo_sim  # noqa: F401
from modo_sim.bench.policies import make_policy
from modo_sim.bench.verdicts import verdict_agreement

ENV_ID = "ModoInsert-v0"
FAMILIES = (("insertctl", 0.0), ("insertctl", 0.25), ("insertctl", 0.5), ("expert", 0.0), ("random",))


def episode(spec: tuple, seed: int, horizon: int) -> tuple[float, bool]:
    from modo_sim.physics.mujoco_backend import INSERT_SCENE_PATH

    env = gym.make(ENV_ID, obs_mode="state", action_mode="position", max_episode_steps=horizon + 1)
    try:
        obs, _ = env.reset(seed=seed)
        pol = make_policy(spec, INSERT_SCENE_PATH)
        pol.reset(seed)
        hist = [obs["state"]]
        info: dict = {}
        for _ in range(horizon):
            obs, _, _, _, info = env.step(pol(hist))
            hist.append(obs["state"])
        return float(info["coverage"]), bool(info["is_success"])
    finally:
        env.close()


def cached(cache: Path | None, name: str, spec: tuple, seed: int, horizon: int) -> tuple[float, bool]:
    key = f"{name}|{seed}|{horizon}"
    if cache is not None and cache.exists():
        for line in cache.read_text().splitlines():
            row = json.loads(line)
            if row["key"] == key:
                return float(row["coverage"]), bool(row["success"])
    cov, ok = episode(spec, seed, horizon)
    if cache is not None:
        with cache.open("a") as f:
            f.write(json.dumps({"key": key, "coverage": cov, "success": ok}) + "\n")
    return cov, ok


def pick_threshold(cov: np.ndarray, ok: np.ndarray, grid: np.ndarray) -> tuple[float, list[dict]]:
    rows = []
    for t in grid:
        a = verdict_agreement(ok.astype(bool), cov >= t)
        rows.append({"threshold": round(float(t), 3), "kappa": a["kappa"], "false_pass_rate": a["false_pass_rate"],
                     "false_fail_rate": a["false_fail_rate"]})
    best = max(rows, key=lambda r: (-1 if r["kappa"] is None else r["kappa"], r["threshold"]))
    return best["threshold"], rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=60, help="training seeds per policy")
    p.add_argument("--first-seed", type=int, default=1000)
    p.add_argument("--horizon", type=int, default=200)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--cache", type=Path, default=None,
                   help="JSON-lines file of finished episodes; a rerun skips them (the planner is slow)")
    a = p.parse_args()
    if a.first_seed + a.episodes > 200_000:
        p.error("use training seeds (below 200000)")
    cov, ok, per = [], [], {}
    for spec in FAMILIES:
        name = make_policy(spec).name if spec[0] != "insertctl" else f"insertctl_eps{spec[1]:g}"
        res = [cached(a.cache, name, spec, a.first_seed + k, a.horizon) for k in range(a.episodes)]
        per[name] = {"success_rate": float(np.mean([r[1] for r in res])),
                     "mean_final_coverage": float(np.mean([r[0] for r in res]))}
        cov += [r[0] for r in res]
        ok += [r[1] for r in res]
        print(name, per[name], flush=True)
    c, o = np.array(cov), np.array(ok)
    thr, sweep = pick_threshold(c, o, np.round(np.arange(0.50, 0.96, 0.01), 2))
    out = {"env_id": ENV_ID, "horizon": a.horizon, "first_seed": a.first_seed, "episodes_per_policy": a.episodes,
           "success_rule": "insertion depth >= 0.05 m at the final step (info['is_success'])",
           "policies": per, "n_episodes": int(len(c)), "chosen_threshold": thr, "sweep": sweep,
           "command": " ".join(["python", *sys.argv])}
    best = next(r for r in sweep if r["threshold"] == thr)
    print("chosen threshold", thr, "kappa", best["kappa"])
    if a.out:
        a.out.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()

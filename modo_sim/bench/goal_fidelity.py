# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Per-goal fidelity on the goal track (issue #433).

On ``ModoPushTGoal-v0`` every start state draws its own target pose, so a world model can be right for easy goals
and wrong for hard ones. This module reads a goal-track Fidelity result (``modo-eval --track goal``), recovers
each start state's goal by resetting the task with that seed, and reports:

- per goal: verdict agreement over the pool's policies, the world model's false passes and false fails, and the
  ranking Spearman over policies (NaN when physics or the model gives every policy the same score);
- per goal group (goal distance from the table centre, absolute goal yaw, start distance to the goal, each split at
  its median): mean agreement, pass-rate bias and Spearman, with 95% bootstrap intervals over the goals in the group;
- the goals where the model's verdicts disagree most with physics, with their goal pose features.

    python -m modo_sim.bench.goal_fidelity RESULT.json [--top 10] [--out report.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from modo_sim.bench.metrics import spearman

__all__ = ["GoalFeatures", "goal_features_for_seeds", "per_goal_rows", "group_summary", "report", "THRESHOLD"]

THRESHOLD = 0.95
GoalFeatures = Callable[[list[int]], list[dict[str, float]]]


def goal_features_for_seeds(seeds: list[int], env_id: str = "ModoPushTGoal-v0") -> list[dict[str, float]]:
    """Reset the goal task with each seed and return its goal pose and simple difficulty features."""
    import gymnasium as gym

    import modo_sim  # noqa: F401  (registers the tasks)

    env = gym.make(env_id)
    out = []
    try:
        for s in seeds:
            _, info = env.reset(seed=int(s))
            gx, gy, gyaw = (float(v) for v in info["target_pose"])
            bxy, byaw, _ = getattr(env.unwrapped, "backend").get_t_block_state()  # noqa: B009
            bx, by, byaw = float(bxy[0]), float(bxy[1]), float(byaw)
            dyaw = float(np.angle(np.exp(1j * (byaw - gyaw))))
            out.append({"goal_x": gx, "goal_y": gy, "goal_yaw": gyaw, "goal_dist_centre": float(np.hypot(gx, gy)),
                        "start_dist": float(np.hypot(bx - gx, by - gy)), "start_yaw_gap": abs(dyaw)})
    finally:
        env.close()
    return out


def _matrix(result: dict, key: str) -> np.ndarray:
    return np.array([p[key] for p in result["policies"]], dtype=float)   # (policies, goals)


def per_goal_rows(result: dict, features: list[dict[str, float]], threshold: float = THRESHOLD) -> list[dict]:
    """One row per goal (start state): verdict agreement over policies, false passes and fails, Spearman."""
    G, W = _matrix(result, "gt_final_coverage_per_seed"), _matrix(result, "wm_final_coverage_per_seed")
    s = result["summary"]
    seeds = list(range(int(s["first_seed"]), int(s["first_seed"]) + G.shape[1]))
    if len(features) != len(seeds):
        raise ValueError(f"{len(features)} goal feature rows for {len(seeds)} start states")
    rows = []
    for j, seed in enumerate(seeds):
        gp, wp = G[:, j] >= threshold, W[:, j] >= threshold
        g, w = G[:, j], W[:, j]
        rho = spearman(g, w) if np.ptp(g) > 0 and np.ptp(w) > 0 else float("nan")
        rows.append({"seed": seed, **features[j], "policies": int(G.shape[0]), "physics_passes": int(gp.sum()), "model_passes": int(wp.sum()),
                     "agreement": float(np.mean(gp == wp)), "false_passes": int(np.sum(wp & ~gp)),
                     "false_fails": int(np.sum(gp & ~wp)), "spearman": rho})
    return rows


def _boot(values: np.ndarray, n_boot: int, rng: np.random.Generator) -> list[float] | None:
    v = values[np.isfinite(values)]
    if len(v) < 2:
        return None
    m = [float(np.mean(rng.choice(v, len(v)))) for _ in range(n_boot)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def group_summary(rows: list[dict], n_boot: int = 1000, seed: int = 0) -> dict[str, Any]:
    """Mean agreement, bias and Spearman for goals below and above the median of each difficulty feature."""
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {}
    for feat in ("goal_dist_centre", "goal_yaw_abs", "start_dist"):
        x = np.array([abs(r["goal_yaw"]) if feat == "goal_yaw_abs" else r[feat] for r in rows])
        med = float(np.median(x))
        out[feat] = {"median": med}
        for name, mask in (("below_median", x <= med), ("above_median", x > med)):
            sub = [r for r, m in zip(rows, mask) if m]
            if not sub:
                out[feat][name] = {"goals": 0}
                continue
            agr = np.array([r["agreement"] for r in sub])
            bias = np.array([(r["model_passes"] - r["physics_passes"]) / r["policies"] for r in sub], dtype=float)
            rho = np.array([r["spearman"] for r in sub])
            out[feat][name] = {
                "goals": len(sub), "agreement": float(agr.mean()), "agreement_ci95": _boot(agr, n_boot, rng),
                "pass_bias": float(bias.mean()), "spearman": float(np.nanmean(rho)) if np.isfinite(rho).any()
                else None, "spearman_ci95": _boot(rho, n_boot, rng), "spearman_defined": int(np.isfinite(rho).sum())}
    return out


def report(result: dict, features: list[dict[str, float]] | None = None, top: int = 10, n_boot: int = 1000,
           threshold: float = THRESHOLD) -> dict[str, Any]:
    """Per-goal rows, group summary and the ``top`` goals with the lowest verdict agreement."""
    s = result["summary"]
    if features is None:
        n = len(result["policies"][0]["gt_final_coverage_per_seed"])
        features = goal_features_for_seeds(list(range(int(s["first_seed"]), int(s["first_seed"]) + n)),
                                           env_id=s.get("env_id", "ModoPushTGoal-v0"))
    rows = per_goal_rows(result, features, threshold)
    worst = sorted(rows, key=lambda r: (r["agreement"], -r["false_fails"] - r["false_passes"], r["seed"]))[:top]
    return {"world_model": s.get("world_model"), "env_id": s.get("env_id"), "first_seed": s["first_seed"],
            "goals": len(rows), "policies": len(result["policies"]), "threshold": threshold,
            "mean_agreement": float(np.mean([r["agreement"] for r in rows])),
            "groups": group_summary(rows, n_boot), "worst_goals": worst, "per_goal": rows}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("result", type=Path, help="goal-track Fidelity result JSON")
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    res = report(json.loads(a.result.read_text(encoding="utf-8")), top=a.top, n_boot=a.bootstrap)
    text = json.dumps(res, indent=1, allow_nan=True)
    if a.out:
        a.out.write_text(text + "\n", encoding="utf-8")
    print(f"{res['goals']} goals, {res['policies']} policies, mean verdict agreement {res['mean_agreement']:.3f}")
    for r in res["worst_goals"]:
        print(f"  seed {r['seed']}: agreement {r['agreement']:.2f}, false fails {r['false_fails']}, false passes "
              f"{r['false_passes']}, goal ({r['goal_x']:+.3f}, {r['goal_y']:+.3f}, yaw {r['goal_yaw']:+.2f}), "
              f"start distance {r['start_dist']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

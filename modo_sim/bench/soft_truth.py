# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Soft ground truth: per-start-state success probability instead of one coin flip (issue #426).

Push-T's closed loop is chaotic: moving the block by less than a millimetre can flip an episode's physics outcome.
One episode per start state is then a single draw of a coin whose bias is the real ground truth. With
``run_benchmark(..., repeats=K)`` each (policy, start state) is also run K more times with the block moved by at
most ``radius`` metres and turned by at most ``yaw_deg`` degrees (the perturbations of ``benchmarks/chaos_map.py``,
far below any camera's or world model's resolution). The success probability of the start state is the share of
the K + 1 episodes (the original included) that end at or above the task's threshold.

:func:`soft_verdict_metrics` scores the world model's episode verdicts against these probabilities:

* **Brier score**: the mean of ``(v - p)^2`` over episodes, with ``v`` the world model's verdict (1 pass, 0 fail)
  and ``p`` the success probability; 0 is perfect, and even a perfect evaluator scores ``mean(p (1 - p))``
  (``brier_floor``), the part of the outcome no evaluator can predict;
* **expected agreement**: the mean of ``v p + (1 - v)(1 - p)``, the chance that the verdict matches a fresh draw
  of physics, next to its ceiling ``mean(max(p, 1 - p))``;
* **calibration**: the expected calibration error and a reliability table (``benchmarks/coverage_calibration.py``'s
  definitions) of the verdicts against the probabilities.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

RADIUS = 5e-4        # m, as benchmarks/chaos_map.py
YAW_DEG = 0.1


def offsets(seed: int, copies: int, radius: float = RADIUS, yaw_deg: float = YAW_DEG) -> np.ndarray:
    """``copies`` block offsets ``(dx, dy, dyaw)`` for ``seed`` (the same draws as ``benchmarks/chaos_map.py``)."""
    rng = np.random.default_rng(50_000 + seed)
    r = radius * np.sqrt(rng.random(copies))
    th = rng.uniform(0, 2 * np.pi, copies)
    yaw = np.deg2rad(rng.uniform(-yaw_deg, yaw_deg, copies))
    return np.stack([r * np.cos(th), r * np.sin(th), yaw], 1)


def perturbed_coverage(policy, seed: int, horizon: int, offset: np.ndarray, env_id: str) -> float:
    """Final coverage of the episode of ``seed`` with the block moved by ``offset``, executed as the benchmark does
    (matched delta actions)."""
    import gymnasium as gym
    import mujoco

    import modo_sim.env  # noqa: F401
    from modo_sim.bench.policies import to_delta
    from modo_sim.bench.protocol import episode_target, reset_policy

    env = gym.make(env_id, obs_mode="state", action_mode="delta").unwrapped
    try:
        env.reset(seed=seed)
        b = env.backend  # type: ignore[attr-defined]
        q = b._qpos_idx
        b.data.qpos[q["t_x"]] += offset[0]
        b.data.qpos[q["t_y"]] += offset[1]
        b.data.qpos[q["t_yaw"]] += offset[2]
        mujoco.mj_forward(b.model, b.data)
        obs = env._get_obs()  # type: ignore[attr-defined]
        reset_policy(policy, seed, episode_target(env_id, seed))
        states = [obs["state"]]
        cov = 0.0
        for _ in range(horizon):
            a = policy(states)
            obs, _, _, _, info = env.step(to_delta(a, states[-1][:2], b))
            states.append(obs["state"])
            cov = float(info["coverage"])
    finally:
        env.close()
    return cov


def success_probabilities(policy, seeds: Sequence[int], gt_final: Sequence[float], horizon: int, repeats: int,
                          threshold: float, env_id: str, radius: float = RADIUS, yaw_deg: float = YAW_DEG,
                          store: Any = None, key: str = "") -> list[float]:
    """Per start state, the share of the original episode (final coverage ``gt_final``) and ``repeats`` perturbed
    copies that end at or above ``threshold``. ``store`` (a ``Checkpoint``) keeps each start state's copies."""
    out = []
    for seed, g in zip(seeds, gt_final):
        k = f"{key}:soft:{seed}"
        covs = store.get_json(k) if store is not None else None
        if covs is None:
            covs = [perturbed_coverage(policy, int(seed), horizon, o, env_id)
                    for o in offsets(int(seed), repeats, radius, yaw_deg)]
            if store is not None:
                store.put_json(k, covs)
        hits = [float(g) >= threshold] + [c >= threshold for c in covs]
        out.append(float(np.mean(hits)))
    return out


def soft_verdict_metrics(p: Sequence[float], wm_final: Sequence[float], threshold: float, bins: int = 10
                         ) -> dict[str, Any]:
    """Brier score, expected agreement and calibration of the world model's verdicts against success
    probabilities ``p`` (one per episode)."""
    p_arr = np.asarray(p, float)
    v = (np.asarray(wm_final, float) >= threshold).astype(float)
    if p_arr.shape != v.shape or p_arr.size == 0:
        raise ValueError("need one success probability per world-model episode")
    edges = np.linspace(0, 1, bins + 1)
    table, ece = [], 0.0
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        sel = (v >= lo) & ((v <= hi) if i == bins - 1 else (v < hi))
        n = int(sel.sum())
        table.append({"lo": float(lo), "hi": float(hi), "n": n, "mean_verdict": float(v[sel].mean()) if n else None,
                      "mean_success_probability": float(p_arr[sel].mean()) if n else None})
        if n:
            ece += n / v.size * abs(float(v[sel].mean()) - float(p_arr[sel].mean()))
    return {"episodes": int(v.size), "brier": float(np.mean((v - p_arr) ** 2)),
            "brier_floor": float(np.mean(p_arr * (1 - p_arr))),
            "expected_agreement": float(np.mean(v * p_arr + (1 - v) * (1 - p_arr))),
            "agreement_ceiling": float(np.mean(np.maximum(p_arr, 1 - p_arr))),
            "ece": float(ece), "reliability": table,
            "uncertain_share": float(np.mean((p_arr > 0) & (p_arr < 1)))}


__all__ = ["offsets", "perturbed_coverage", "soft_verdict_metrics", "success_probabilities"]

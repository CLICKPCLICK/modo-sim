# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Ensembles of world models across architectures (issue #439).

Models from different families make different mistakes. Two ways to combine them are provided:

* :class:`EnsembleWorldModel` runs several world models side by side behind the world-model API and returns the
  mean predicted pose at every step (positions averaged; the block's yaw averaged as a unit vector). It is a
  normal world model, so ``run_benchmark`` and ``modo-eval`` score it like any other.
* :func:`combine_results` combines committed Fidelity results of the same episodes without running anything: the
  ``mean`` of the members' imagined final coverage, or a majority ``vote`` of their verdicts. It refuses results
  that did not score the same episodes (different policies, start states, horizon, protocol or physics outcomes).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from modo_sim.bench.world_model_api import WorldModelAPI

__all__ = ["EnsembleWorldModel", "combine_results", "MUST_MATCH"]

MUST_MATCH = ("env_id", "protocol", "horizon", "first_seed", "seeds")


def _mean_pose(poses: Sequence[np.ndarray]) -> np.ndarray:
    """Mean of (..., 6) poses: pusher and block positions averaged, (cos, sin) of the yaw averaged and normalised."""
    P = np.mean(np.stack([np.asarray(p, dtype=float) for p in poses]), axis=0)
    n = np.hypot(P[..., 4], P[..., 5])
    n = np.where(n > 1e-9, n, 1.0)
    P[..., 4] /= n
    P[..., 5] /= n
    return P


class EnsembleWorldModel(WorldModelAPI):
    """The mean prediction of several world models that share a context length."""

    def __init__(self, members: Sequence[WorldModelAPI], name: str | None = None) -> None:
        if len(members) < 2:
            raise ValueError("an ensemble needs at least two world models")
        contexts = {int(m.context) for m in members}
        if len(contexts) != 1:
            raise ValueError(f"members must share a context length, got {sorted(contexts)}")
        if any(getattr(m, "privileged", False) for m in members):
            raise ValueError("privileged members (oracles) cannot join an ensemble")
        self.members = list(members)
        self.context = contexts.pop()
        self.name = name or "ensemble(" + "+".join(str(m.name) for m in members) + ")"

    def reset(self, frames: np.ndarray, actions: np.ndarray, states: np.ndarray | None = None) -> np.ndarray:
        """Reset every member on the same context; return the mean context poses."""
        return _mean_pose([m.reset(frames, actions) for m in self.members])

    def step(self, action: np.ndarray) -> np.ndarray:
        """Step every member with the same action; return the mean predicted pose."""
        return _mean_pose([m.step(action) for m in self.members])


def _check_same_episodes(results: Sequence[dict]) -> list[str]:
    first = results[0]
    for r in results[1:]:
        for k in MUST_MATCH:
            if r["summary"].get(k) != first["summary"].get(k):
                raise ValueError(f"results differ in {k}: {first['summary'].get(k)!r} vs {r['summary'].get(k)!r}")
    names = [p["policy"] for p in first["policies"]]
    for r in results[1:]:
        if [p["policy"] for p in r["policies"]] != names:
            raise ValueError("results score different policies (or in a different order)")
        for a, b in zip(first["policies"], r["policies"]):
            if not np.array_equal(a["gt_final_coverage_per_seed"], b["gt_final_coverage_per_seed"]):
                raise ValueError(f"physics outcomes differ for {a['policy']}: not the same episodes")
    return names


def combine_results(results: Sequence[dict], method: str = "mean", threshold: float = 0.95) -> dict[str, Any]:
    """Combine Fidelity results of the same episodes into one set of rows.

    ``mean``: imagined final coverage per episode averaged over the members. ``vote``: an episode is imagined as a
    pass when more than half of the members imagine it as a pass (its coverage is then the mean over the members
    that agree with the vote, so rankings use comparable numbers). Returns ``{"policies": rows}`` with the physics
    coverage unchanged.
    """
    if len(results) < 2:
        raise ValueError("combine at least two results")
    if method not in ("mean", "vote"):
        raise ValueError(f"method must be 'mean' or 'vote', got {method!r}")
    _check_same_episodes(results)
    rows = []
    for i, base in enumerate(results[0]["policies"]):
        W = np.array([r["policies"][i]["wm_final_coverage_per_seed"] for r in results], dtype=float)
        if method == "mean":
            w = W.mean(0)
        else:
            passes = W >= threshold
            vote = passes.sum(0) * 2 > len(results)
            agree = passes == vote[None, :]
            w = np.where(agree, W, np.nan)
            w = np.nanmean(w, axis=0)
        g = np.asarray(base["gt_final_coverage_per_seed"], dtype=float)
        rows.append({"policy": base["policy"], "gt_final_coverage_per_seed": g.tolist(),
                     "wm_final_coverage_per_seed": w.tolist(), "gt_final_coverage": float(g.mean()),
                     "wm_final_coverage": float(w.mean())})
    return {"policies": rows}

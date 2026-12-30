# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Meta-evaluator (issue #471): combine cheap ranking signals into one ranking.

No single cheap signal (world-model rollouts, fitted Q evaluation, replay error, action error, ...) may be best.
Two combinations, both on signals oriented so that higher is better:

* **Rank averaging** (``rank_average``): each policy's mean rank over the signals (average ranks for ties). It
  needs no physics at all.
* **Stacker** (``lopo_stacker``): a ridge regression from the standardised signals to the physics score, trained
  **leave one policy out**. Each policy's prediction comes from a regression fitted on the other policies only, so
  its own physics outcome never enters its own prediction. It does need physics outcomes of the other policies, so
  it is a "few physics labels" evaluator, not a rollout-free one.

``compare`` scores every signal alone and both combinations against physics with Spearman (all and core
policies) and MMRV.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from modo_sim.bench.metrics import TRIVIAL_POLICIES, _average_ranks, mmrv, spearman


def _matrix(signals: Mapping[str, np.ndarray], n: int) -> tuple[list[str], np.ndarray]:
    names = list(signals)
    if not names:
        raise ValueError("no signals")
    M = np.stack([np.asarray(signals[k], dtype=float) for k in names], 1)
    if M.shape != (n, len(names)) or not np.all(np.isfinite(M)):
        raise ValueError(f"every signal needs one finite value per policy ({n}); got {M.shape}")
    return names, M


def rank_average(signals: Mapping[str, np.ndarray]) -> np.ndarray:
    """Each policy's mean rank over the signals (higher = better)."""
    n = len(next(iter(signals.values())))
    _, M = _matrix(signals, n)
    return np.mean([_average_ranks(M[:, j]) for j in range(M.shape[1])], 0)


def lopo_stacker(signals: Mapping[str, np.ndarray], truth: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Leave-one-policy-out ridge predictions of ``truth`` from the signals (one prediction per policy)."""
    truth = np.asarray(truth, dtype=float)
    n = len(truth)
    if n < 3:
        raise ValueError("the stacker needs at least three policies")
    if alpha <= 0:
        raise ValueError("alpha must be > 0")
    _, M = _matrix(signals, n)
    out = np.empty(n)
    for i in range(n):
        tr = np.arange(n) != i
        mu, sd = M[tr].mean(0), M[tr].std(0)
        sd = np.where(sd > 1e-12, sd, 1.0)
        X = (M[tr] - mu) / sd
        y_mu = truth[tr].mean()
        w = np.linalg.solve(X.T @ X + alpha * np.eye(X.shape[1]), X.T @ (truth[tr] - y_mu))
        out[i] = y_mu + ((M[i] - mu) / sd) @ w
    return out


def _scores(truth: np.ndarray, pred: np.ndarray, names: list[str]) -> dict:
    core = np.array([p not in TRIVIAL_POLICIES for p in names])

    def fin(x):
        return float(x) if np.isfinite(x) else None

    return {"spearman": fin(spearman(truth, pred)),
            "core_spearman": fin(spearman(truth[core], pred[core])) if core.sum() >= 3 else None,
            "mmrv": fin(mmrv(truth, pred))}


def compare(signals: Mapping[str, np.ndarray], truth: np.ndarray, policies: list[str], alpha: float = 1.0) -> dict:
    """Spearman, core Spearman and MMRV of every signal alone and of both combinations, against ``truth``."""
    truth = np.asarray(truth, dtype=float)
    out = {"signals": {k: _scores(truth, np.asarray(v, float), policies) for k, v in signals.items()}}
    if len(signals) >= 2:
        out["rank_average"] = _scores(truth, rank_average(signals), policies)
        out["stacker"] = _scores(truth, lopo_stacker(signals, truth, alpha), policies)
    return out


__all__ = ["compare", "lopo_stacker", "rank_average"]

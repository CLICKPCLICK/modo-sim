# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Out-of-distribution policy detector (issue #472): flag policies the world model should not judge.

A world model is only trustworthy where it has seen data. Before trusting its verdict on a policy, ask how far
the states that policy visits are from the model's training data. ``StateReference`` holds a sample of the training
states (``chunk_*/episode_*.npz`` from ``training/generate_dataset.py``, standardised per dimension) and scores a
set of visited states by their mean distance to the ``k`` nearest training states. The score is divided by the
same distance measured for held-out training states, so **1 means "as close as the training data is to itself"**
and larger means further out.

``modo-eval --ood-data DATASET`` scores every policy on the states it visits in physics during the benchmark (no
extra rollouts) and prints the score next to the results; ``summary.ood`` then holds, across policies, the Spearman
correlation of the score with the policy's verdict error (1 - its pass/fail agreement with physics) and with its
absolute coverage gap. Without the flag nothing changes.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

STRIDE = 5          # score every 5th visited state (100 ms apart)


class StateReference:
    """A standardised sample of training states and the k-NN distance scale of the data itself."""

    def __init__(self, states: np.ndarray, k: int = 5, max_states: int = 20000, seed: int = 0) -> None:
        S = np.asarray(states, np.float64)
        if S.ndim != 2 or len(S) < 2 * k + 2 or not np.all(np.isfinite(S)):
            raise ValueError(f"need a finite (N, D) array with N > {2 * k + 1}; got {S.shape}")
        if k < 1:
            raise ValueError("k must be >= 1")
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(S))
        n_hold = max(k + 1, min(1000, len(S) // 10))
        hold, ref = S[perm[:n_hold]], S[perm[n_hold:]][:max_states]
        self.mu = ref.mean(0)
        sd = ref.std(0)
        self.sd = np.where(sd > 1e-9, sd, 1.0)
        self.ref = ((ref - self.mu) / self.sd).astype(np.float32)
        self.k = int(min(k, len(self.ref)))
        self.scale = 1.0
        self.scale = float(np.mean(self._knn(hold))) or 1.0

    def _knn(self, X: np.ndarray, chunk: int = 512) -> np.ndarray:
        """Mean distance of each row of ``X`` (raw states) to its k nearest reference states."""
        Z = ((np.asarray(X, np.float64) - self.mu) / self.sd).astype(np.float32)
        r2 = np.einsum("nd,nd->n", self.ref, self.ref)
        out = np.empty(len(Z))
        for i in range(0, len(Z), chunk):
            q = Z[i:i + chunk]
            d2 = np.maximum(r2[None] - 2 * q @ self.ref.T + np.einsum("nd,nd->n", q, q)[:, None], 0.0)
            nn = np.partition(d2, self.k - 1, axis=1)[:, :self.k]
            out[i:i + chunk] = np.sqrt(nn).mean(1)
        return out

    def score(self, states: np.ndarray, stride: int = STRIDE) -> float:
        """Mean k-NN distance of the visited ``states`` (every ``stride``-th) over the data's own scale."""
        S = np.asarray(states, np.float64)[::max(1, stride)]
        if len(S) == 0:
            raise ValueError("no states to score")
        return float(np.mean(self._knn(S)) / self.scale)


def load_states(data: str | Path, max_episodes: int | None = None) -> np.ndarray:
    """Every state of the Modo episodes under ``data`` (``chunk_*/episode_*.npz``)."""
    files = sorted(Path(data).glob("chunk_*/episode_*.npz"))[:max_episodes]
    if not files:
        raise FileNotFoundError(f"no Modo episodes (chunk_*/episode_*.npz) under {data}")
    out = []
    for f in files:
        with np.load(f) as z:
            out.append(np.asarray(z["state"], np.float64))
    return np.concatenate(out)


@lru_cache(maxsize=2)
def reference(data: str, k: int = 5, max_states: int = 20000) -> StateReference:
    """The reference for a dataset folder, built once per process."""
    return StateReference(load_states(data), k=k, max_states=max_states)


def ood_summary(rows: list[dict], verdicts: dict | None) -> dict | None:
    """Across policies: Spearman of ``ood_score`` with verdict error and with absolute coverage gap."""
    from modo_sim.bench.metrics import spearman

    if not rows or any("ood_score" not in r for r in rows):
        return None
    score = [r["ood_score"] for r in rows]
    gap = [abs(r["wm_final_coverage"] - r["gt_final_coverage"]) for r in rows]
    out = {"scores": {r["policy"]: r["ood_score"] for r in rows},
           "spearman_with_abs_gap": _finite(spearman(score, gap)) if len(rows) >= 3 else None,
           "spearman_with_verdict_error": None}
    per = (verdicts or {}).get("per_policy") or {}
    if per and all(r["policy"] in per and per[r["policy"]].get("agreement") is not None for r in rows):
        err = [1.0 - per[r["policy"]]["agreement"] for r in rows]
        out["verdict_error"] = {r["policy"]: e for r, e in zip(rows, err)}
        out["spearman_with_verdict_error"] = _finite(spearman(score, err)) if len(rows) >= 3 else None
    return out


def _finite(x: float) -> float | None:
    return float(x) if np.isfinite(x) else None


__all__ = ["STRIDE", "StateReference", "load_states", "ood_summary", "reference"]

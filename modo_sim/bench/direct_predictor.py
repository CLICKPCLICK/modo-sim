# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Direct success predictor: a no-rollout baseline from the start state and the policy's identity (issue #493).

If a classifier that only sees the start state and a description of the policy predicts physics outcomes as well
as a world model does, the world model's rollouts add little. This module is that classifier.

* **Start-state features** (7): pusher x, y, block x, y, the cosine and sine of the block's yaw (metres, as in
  the 11-D state) and the coverage at reset. They are read from ``env.reset(seed)``; no step is taken.
* **Policy descriptor** (6): family indicators (Diffusion Policy checkpoint, scripted planner, random, hold),
  the Diffusion Policy's training progress ``log10(step) - 4`` (0 for other families) and the planner's action
  noise (0 for other families). It is computed from the pool name alone (``describe``), so a policy left out of
  training still has a descriptor.
* **Model**: L2-regularised logistic regression (Newton's method, numpy only) on the descriptor, the
  standardised start features and every product of one descriptor entry with one start feature, so each family
  can have its own sense of which start states are hard. The bias is not regularised. The label is physics
  success: final coverage at least the task's success threshold.

Leakage rule: ``fit`` refuses outcomes from any seed in the benchmark's dev, out-of-distribution or test ranges
(``modo_sim.bench.splits``). Only the start states of the evaluation seeds are read, never their outcomes.

Leave-one-policy-out (``lopo_predict``): each policy is predicted by a model fitted on the other policies only.
A family with one member (``random``, ``hold``) is then an unseen family: its indicator is zero in every training
row, so its prediction comes from the bias and the start-state terms alone. That is the honest answer for an
unseen family, not a bug.
"""

from __future__ import annotations

import re

import numpy as np

from modo_sim.bench.splits import DEV_FIRST_SEED, TEST_LAST_SEED

FAMILIES = ("dp", "expert", "random", "hold")
START_FIELDS = ("pusher_x", "pusher_y", "block_x", "block_y", "block_cos", "block_sin", "start_coverage")
DESCRIPTOR_FIELDS = ("is_dp", "is_expert", "is_random", "is_hold", "dp_progress", "expert_noise")
_DP = re.compile(r"^dp_pusht_state_step(\d+)$")
_EXPERT = re.compile(r"^expert_eps(\d+(?:\.\d+)?)$")


def describe(name: str) -> np.ndarray:
    """Policy descriptor (6,) for a pool name: ``dp_pusht_state_step<N>``, ``expert_eps<e>``, ``random``, ``hold``."""
    d = np.zeros(len(DESCRIPTOR_FIELDS))
    if m := _DP.match(name):
        d[0], d[4] = 1.0, np.log10(int(m.group(1))) - 4.0
    elif m := _EXPERT.match(name):
        d[1], d[5] = 1.0, float(m.group(1))
    elif name == "random":
        d[2] = 1.0
    elif name == "hold":
        d[3] = 1.0
    else:
        raise ValueError(f"no descriptor for policy {name!r}")
    return d


def start_features(states: np.ndarray, coverage: np.ndarray) -> np.ndarray:
    """Start-state features (N, 7) from reset states (N, 11) and the coverage at reset (N,)."""
    S = np.asarray(states, np.float64)
    c = np.asarray(coverage, np.float64).reshape(-1, 1)
    if S.ndim != 2 or S.shape[1] != 11 or len(S) != len(c):
        raise ValueError(f"need states (N, 11) and coverage (N,); got {S.shape} and {c.shape}")
    return np.concatenate([S[:, [0, 1, 4, 5, 6, 7]], c], 1)


def check_training_seeds(seeds) -> None:
    """Refuse any seed in the benchmark's dev, out-of-distribution or test ranges (the leakage rule)."""
    s = np.asarray(list(seeds), dtype=np.int64)
    bad = s[(s >= DEV_FIRST_SEED) & (s <= TEST_LAST_SEED)]
    if bad.size:
        raise ValueError(f"training outcomes from benchmark start states ({DEV_FIRST_SEED}-{TEST_LAST_SEED}) are "
                         f"not allowed: seeds {sorted(set(bad.tolist()))[:5]}")


class SuccessClassifier:
    """Logistic regression on (policy descriptor, start features, their products); see the module docstring."""

    def __init__(self, l2: float = 1.0, iters: int = 50, tol: float = 1e-8) -> None:
        if l2 <= 0:
            raise ValueError("l2 must be > 0 (it keeps the fit finite when a family always passes or fails)")
        self.l2, self.iters, self.tol = float(l2), int(iters), float(tol)
        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None
        self.w: np.ndarray | None = None

    def _design(self, names, X) -> np.ndarray:
        assert self.mu is not None and self.sd is not None
        D = np.stack([describe(n) for n in names])
        Z = (np.asarray(X, np.float64) - self.mu) / self.sd
        inter = (D[:, :, None] * Z[:, None, :]).reshape(len(D), -1)
        return np.concatenate([np.ones((len(D), 1)), D, Z, inter], 1)

    def fit(self, names, X, passed, seeds) -> "SuccessClassifier":
        """``names`` (N,) pool names, ``X`` (N, 7) start features, ``passed`` (N,) physics outcomes, ``seeds`` (N,)."""
        names, X, y = list(names), np.asarray(X, np.float64), np.asarray(passed, np.float64)
        if not (len(names) == len(X) == len(y) == len(list(seeds))) or len(y) == 0:
            raise ValueError("names, features, outcomes and seeds must have the same, non-zero length")
        if not np.all(np.isfinite(X)):
            raise ValueError("non-finite start features")
        check_training_seeds(seeds)
        self.mu, sd = X.mean(0), X.std(0)
        self.sd = np.where(sd > 1e-9, sd, 1.0)
        A = self._design(names, X)
        reg = np.full(A.shape[1], self.l2)
        reg[0] = 0.0
        w = np.zeros(A.shape[1])
        for _ in range(self.iters):
            p = 1 / (1 + np.exp(-np.clip(A @ w, -30, 30)))
            grad = A.T @ (p - y) + reg * w
            H = (A * (p * (1 - p))[:, None]).T @ A + np.diag(reg) + 1e-9 * np.eye(len(w))
            step = np.linalg.solve(H, grad)
            w -= step
            if np.max(np.abs(step)) < self.tol:
                break
        self.w = w
        return self

    def predict_proba(self, names, X) -> np.ndarray:
        """Probability of physics success (N,)."""
        if self.w is None:
            raise RuntimeError("fit the classifier first")
        return 1 / (1 + np.exp(-np.clip(self._design(list(names), X) @ self.w, -30, 30)))


def _stack(records: dict, skip: str | None = None):
    names, X, y, seeds = [], [], [], []
    for name, r in records.items():
        if name == skip:
            continue
        n = len(r["seeds"])
        names += [name] * n
        X.append(start_features(r["start_state"], r["start_coverage"]))
        y.append(np.asarray(r["passed"], bool))
        seeds += list(r["seeds"])
    if not names:
        raise ValueError("no training records")
    return names, np.concatenate(X), np.concatenate(y), seeds


def in_pool_predict(records: dict, X_eval: np.ndarray, pool, l2: float = 1.0) -> dict[str, np.ndarray]:
    """One model fitted on every policy's training records; success probability of each pool policy at ``X_eval``."""
    clf = SuccessClassifier(l2).fit(*_stack(records))
    return {p: clf.predict_proba([p] * len(X_eval), X_eval) for p in pool}


def lopo_predict(records: dict, X_eval: np.ndarray, pool, l2: float = 1.0) -> dict[str, np.ndarray]:
    """Leave-one-policy-out: each policy predicted by a model fitted without that policy's records."""
    out = {}
    for p in pool:
        clf = SuccessClassifier(l2).fit(*_stack(records, skip=p))
        out[p] = clf.predict_proba([p] * len(X_eval), X_eval)
    return out


__all__ = ["DESCRIPTOR_FIELDS", "FAMILIES", "START_FIELDS", "SuccessClassifier", "check_training_seeds",
           "describe", "in_pool_predict", "lopo_predict", "start_features"]

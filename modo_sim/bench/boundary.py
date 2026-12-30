# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Failure-boundary agreement: when physics changes a policy's success, does the world model follow?

For one policy, a scan over a physical parameter (friction, mass) gives a true success rate and an
imagined success rate at each value. A boundary pair is two neighbouring values whose true success
differs by at least ``delta``. For these pairs we report, as in WorldFailBench (Zhang et al. 2026):

- order accuracy: the share of pairs where the imagined change has the same nonzero sign as the true one;
- gap error: the mean absolute difference between the true and imagined changes;
- understated share: the share of pairs whose imagined change is smaller in size than the true one.

Rates over no pairs are ``None``.
"""

from __future__ import annotations

import numpy as np


def boundary_pairs(gt_rates, delta: float = 0.3) -> list[tuple[int, int]]:
    """Indices (i, i+1) of neighbouring scan values whose true success differs by at least ``delta``."""
    g = np.asarray(gt_rates, dtype=float)
    return [(i, i + 1) for i in range(len(g) - 1) if abs(g[i + 1] - g[i]) >= delta - 1e-12]


def boundary_agreement(gt_rates, wm_rates, delta: float = 0.3) -> dict:
    """Order accuracy, gap error and understated share over the boundary pairs of one scan."""
    g = np.asarray(gt_rates, dtype=float)
    w = np.asarray(wm_rates, dtype=float)
    if g.shape != w.shape:
        raise ValueError(f"scan lengths differ: {g.size} vs {w.size}")
    pairs = boundary_pairs(g, delta)
    if not pairs:
        return {"n_pairs": 0, "order_accuracy": None, "gap_error": None, "understated": None}
    dg = np.array([g[j] - g[i] for i, j in pairs])
    dw = np.array([w[j] - w[i] for i, j in pairs])
    return {"n_pairs": len(pairs),
            "order_accuracy": float(np.mean(dg * dw > 0)),
            "gap_error": float(np.mean(np.abs(dg - dw))),
            "understated": float(np.mean(np.abs(dw) < np.abs(dg)))}


def pooled_boundary(scans: dict, delta: float = 0.3) -> dict:
    """Pool boundary pairs over several scans: ``{name: (gt_rates, wm_rates)}``."""
    dg, dw = [], []
    for g, w in scans.values():
        g, w = np.asarray(g, float), np.asarray(w, float)
        for i, j in boundary_pairs(g, delta):
            dg.append(g[j] - g[i])
            dw.append(w[j] - w[i])
    if not dg:
        return {"n_pairs": 0, "order_accuracy": None, "gap_error": None, "understated": None}
    dga, dwa = np.array(dg), np.array(dw)
    return {"n_pairs": int(dga.size), "order_accuracy": float(np.mean(dga * dwa > 0)),
            "gap_error": float(np.mean(np.abs(dga - dwa))), "understated": float(np.mean(np.abs(dwa) < np.abs(dga)))}

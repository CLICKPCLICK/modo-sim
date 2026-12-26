# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Ranking and agreement metrics of the Fidelity Benchmark, with NumPy only.

These functions used to live in :mod:`modo_sim.bench.fidelity`, which imports PyTorch, Gymnasium and MuJoCo;
they are here so results can be analysed (and the tests of the metrics run) without those packages.
:mod:`modo_sim.bench.fidelity` re-exports every name, so old imports keep working.

``core_metrics`` reports the ranking metrics without the trivial anchor policies (``random`` and ``hold``
by default): those two leave the block where it starts, so any model that keeps it still ranks them
correctly for free and inflates Spearman on small pools.
"""

from __future__ import annotations

import numpy as np

SUCCESS_COVERAGE = 0.95  # the task's success threshold (final coverage), shared by every verdict metric

TRIVIAL_POLICIES = ("random", "hold")


def _average_ranks(x) -> np.ndarray:
    """Ranks with ties given their average rank (as scipy.stats.rankdata)."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(len(x), dtype=float)
    for v in np.unique(x):
        tied = x == v
        if tied.sum() > 1:
            ranks[tied] = ranks[tied].mean()
    return ranks


def spearman(x, y) -> float:
    """Spearman rank correlation with tied values given average ranks; NaN if either side is constant."""
    rx, ry = _average_ranks(x), _average_ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def pearson(x, y) -> float:
    """Pearson correlation; NaN (without a NumPy warning) if either side is constant."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def kendall_tau_b(x, y) -> float:
    """Kendall's tau-b (tie-corrected, as scipy.stats.kendalltau); NaN if either side is constant."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    n = len(x)
    conc = disc = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = np.sign(x[i] - x[j]), np.sign(y[i] - y[j])
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif dx == dy:
                conc += 1
            else:
                disc += 1
    denom = np.sqrt((conc + disc + tx) * (conc + disc + ty))
    return float((conc - disc) / denom) if denom > 0 else float("nan")


def auroc(score, label) -> float:
    """Area under the ROC curve for ``score`` separating ``label`` True from False, ties counted as half
    (the Mann-Whitney statistic, as sklearn.metrics.roc_auc_score). NaN if either class is empty."""
    score, label = np.asarray(score, dtype=float), np.asarray(label, dtype=bool)
    n_pos, n_neg = int(label.sum()), int((~label).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = _average_ranks(score) + 1
    return float((r[label].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def pairwise_agreement(true, pred, tol: float = 0.0) -> float:
    """Share of policy pairs that the prediction orders like the truth.

    Pairs whose true scores differ by ``tol`` or less are treated as ties and left out, so near-tied policies
    (which even physics cannot order reliably) do not count either way. NaN if no pair is left.
    """
    true, pred = np.asarray(true, dtype=float), np.asarray(pred, dtype=float)
    ok = total = 0
    for i in range(len(true)):
        for j in range(i + 1, len(true)):
            if abs(true[i] - true[j]) <= tol:
                continue
            total += 1
            ok += np.sign(pred[i] - pred[j]) == np.sign(true[i] - true[j])
    return float(ok / total) if total else float("nan")


def mmrv(true, pred) -> float:
    """Mean maximum rank violation (as in SIMPLER, Li et al. 2024).

    Ties: two policies with equal true scores never form a violation (their gap is 0). Two policies whose
    predicted scores are equal but whose true scores differ count as a violation for the truly worse one: the
    model failed to separate them. This is why the frozen world, which scores every policy the same, gets a
    large MMRV. The rule is unchanged since protocol v0.1, so stored MMRV values stay comparable.
    """
    n = len(true)
    worst = []
    for i in range(n):
        v = [abs(true[i] - true[j]) for j in range(n) if (pred[i] < pred[j]) != (true[i] < true[j])]
        worst.append(max(v) if v else 0.0)
    return float(np.mean(worst))


def core_metrics(rows: list[dict], exclude=TRIVIAL_POLICIES, tol: float = 0.0) -> dict:
    """Ranking metrics on the policies that are not trivial anchors.

    ``rows`` are a result file's per-policy rows (``policy``, ``gt_final_coverage``, ``wm_final_coverage``).
    Returns Spearman, Kendall tau-b, MMRV, pairwise agreement (pairs closer than ``tol`` left out) and the
    number of policies kept. Metrics are NaN when fewer than three policies are left.
    """
    kept = [r for r in rows if r["policy"] not in set(exclude)]
    gt = [r["gt_final_coverage"] for r in kept]
    wm = [r["wm_final_coverage"] for r in kept]
    out = {"n_policies": len(kept), "excluded": [r["policy"] for r in rows if r["policy"] in set(exclude)]}
    if len(kept) < 3:
        return {**out, "spearman": float("nan"), "kendall_tau_b": float("nan"), "mmrv": float("nan"),
                "pairwise_agreement": float("nan")}
    return {**out, "spearman": spearman(gt, wm), "kendall_tau_b": kendall_tau_b(gt, wm), "mmrv": mmrv(gt, wm),
            "pairwise_agreement": pairwise_agreement(gt, wm, tol=tol)}


def p_better(gt, pred_a, pred_b, n_boot: int = 2000, seed: int = 0, metric=None) -> dict:
    """Probability that model A ranks the policies more like the truth than model B does.

    ``gt``, ``pred_a`` and ``pred_b`` are (policies x start states) arrays of final coverage from the same
    start states. Start states are resampled together for all three (a paired bootstrap); in each draw the
    policies' mean scores are ranked and compared with ``metric`` (Spearman by default). Ties count half.
    Returns ``p`` and the bootstrap mean of metric(A) - metric(B) with its 95% interval.
    """
    metric = metric or spearman
    gt, a, b = (np.asarray(v, dtype=float) for v in (gt, pred_a, pred_b))
    if not (gt.shape == a.shape == b.shape) or gt.ndim != 2:
        raise ValueError(f"need three equal (policies, start states) arrays, got {gt.shape}, {a.shape}, {b.shape}")
    rng = np.random.default_rng(seed)
    n = gt.shape[1]
    wins, diffs = 0.0, []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        g = gt[:, idx].mean(1)
        ma, mb = metric(g, a[:, idx].mean(1)), metric(g, b[:, idx].mean(1))
        if np.isnan(ma) or np.isnan(mb):
            continue
        d = ma - mb
        diffs.append(d)
        wins += 1.0 if d > 0 else 0.5 if d == 0 else 0.0
    if not diffs:
        return {"p": float("nan"), "diff": float("nan"), "ci95": [float("nan"), float("nan")], "n_used": 0}
    d_arr = np.asarray(diffs)
    return {"p": float(wins / len(d_arr)), "diff": float(d_arr.mean()),
            "ci95": [float(np.quantile(d_arr, 0.025)), float(np.quantile(d_arr, 0.975))], "n_used": int(len(d_arr))}

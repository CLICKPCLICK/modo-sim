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


def physics_episode_equivalent(gt, wm, exclude_rows=None, n_rep: int = 300, seed: int = 0, metric=None) -> dict:
    """How many physics episodes per policy the world model's ranking is worth.

    ``gt`` and ``wm`` are (policies x start states) arrays of final scores from the same start states.
    In each repetition the start states are split in two random halves A and B. The truth is the policies'
    mean physics score on A. The world model scores all of B (imagined episodes are cheap); ``physics-n``
    scores ``n`` start states drawn from B, the same ones for every policy. The physics-episode equivalent
    (PEE) is the smallest ``n`` whose average ``metric`` (Spearman by default) to the truth reaches the
    world model's average. The truth is itself noisy, but it penalises both sides in the same way.

    ``exclude_rows`` drops rows (for example the trivial anchors) before the analysis. Returns ``pee`` (None
    if the world model beats every ``n`` up to half the start states, see ``pee_lower_bound``), the world
    model's average metric, and the physics curve. A world model whose errors are bias, not noise, gets a
    small PEE however many imagined episodes it runs: averaging more imagined episodes does not remove bias.
    """
    metric = metric or spearman
    gt, wm = np.asarray(gt, dtype=float), np.asarray(wm, dtype=float)
    if gt.shape != wm.shape or gt.ndim != 2:
        raise ValueError(f"need two equal (policies, start states) arrays, got {gt.shape} and {wm.shape}")
    if exclude_rows is not None:
        keep = [i for i in range(len(gt)) if i not in set(exclude_rows)]
        gt, wm = gt[keep], wm[keep]
    n_pol, n = gt.shape
    if n_pol < 3 or n < 4:
        raise ValueError("need at least 3 policies and 4 start states")
    half = n // 2
    rng = np.random.default_rng(seed)
    wm_vals, curve = [], np.zeros((n_rep, half))
    for r in range(n_rep):
        perm = rng.permutation(n)
        a, b = perm[:half], perm[half:2 * half]
        truth = gt[:, a].mean(1)
        wm_vals.append(metric(truth, wm[:, b].mean(1)))
        for k in range(1, half + 1):
            curve[r, k - 1] = metric(truth, gt[:, rng.choice(b, k, replace=False)].mean(1))
    wm_mean = float(np.nanmean(wm_vals))
    phys = np.nanmean(curve, 0)
    hit = np.flatnonzero(phys >= wm_mean)
    return {"pee": int(hit[0] + 1) if hit.size else None, "pee_lower_bound": int(half),
            "wm_metric": wm_mean, "physics_curve": [float(v) for v in phys], "n_rep": int(n_rep)}


def ppi_mean(gt_paired, wm_paired, wm_all, lam: float | None = None) -> dict:
    """Prediction-powered estimate of a policy's mean score (PPI++, Angelopoulos et al. 2023).

    ``gt_paired`` and ``wm_paired`` are physics and imagined scores on the same ``n`` start states;
    ``wm_all`` are imagined scores on all ``N`` start states (cheap). The estimate is
    ``lam * mean(wm_all) + mean(gt_paired - lam * wm_paired)``: unbiased for the physics mean for any fixed
    ``lam``, and with lower variance than ``mean(gt_paired)`` when episode scores of the two agree. ``lam``
    defaults to the variance-optimal value fitted on the pairs, clipped to [0, 1] (0 = physics only).

    Returns the estimate, ``lam``, and the variance ratio implied by the pairs (physics-only variance over
    the estimate's; above 1 means the world model saves physics episodes). On Modo's Push-T files the
    per-episode correlation of physics and imagined coverage is only about 0.2 to 0.5, so the saving is small.
    """
    g, w, wa = (np.asarray(v, dtype=float).ravel() for v in (gt_paired, wm_paired, wm_all))
    if g.shape != w.shape:
        raise ValueError(f"paired arrays differ in length: {g.size} vs {w.size}")
    n, big_n = g.size, wa.size
    if n < 2:
        raise ValueError("need at least two paired episodes")
    if lam is None:
        vw = np.var(w, ddof=1)
        lam = 0.0 if vw == 0 else float(np.clip(np.cov(g, w)[0, 1] / vw, 0.0, 1.0))
    est = lam * wa.mean() + np.mean(g - lam * w)
    var_phys = np.var(g, ddof=1) / n
    var_ppi = np.var(g - lam * w, ddof=1) / n + lam ** 2 * np.var(wa, ddof=1) / big_n
    ratio = float(var_phys / var_ppi) if var_ppi > 0 else float("nan")
    return {"estimate": float(est), "lam": float(lam), "variance_ratio": ratio, "n_paired": int(n), "n_wm": int(big_n)}

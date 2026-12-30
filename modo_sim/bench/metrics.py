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
# Tasks whose success is not "coverage >= 0.95": the coverage threshold that best matches the task's own success
# rule, fixed on training seeds before any benchmark run (see the file named for each).
TASK_SUCCESS_COVERAGE: dict[str, float] = {
    "ModoInsert-v0": 0.64,   # research/results/analysis/insert_success_threshold.json
}



# the stable public API (docs/api.md); a change here needs a changelog entry
__all__ = ["NEAR_TIE", "SUCCESS_COVERAGE", "TASK_SUCCESS_COVERAGE", "TRIVIAL_POLICIES", "auroc", "bias_lines",
           "core_metrics", "holm", "kendall_tau_b", "mmrv", "p_better", "pairwise_agreement", "pearson", "pee_text", "percentile_ci",
           "physics_episode_equivalent", "policy_bias", "pool_difficulty", "pool_difficulty_of_rows", "ppi_mean",
           "simpler_metrics", "spearman", "success_coverage", "success_rate_mae"]

def success_coverage(env_id: str | None) -> float:
    """Final-coverage threshold of a pass on ``env_id`` (0.95 unless the task has its own)."""
    return TASK_SUCCESS_COVERAGE.get(env_id or "", SUCCESS_COVERAGE)

TRIVIAL_POLICIES = ("random", "hold")


def _finite(name: str, v) -> np.ndarray:
    """``v`` as a 1-D float array; ValueError if it is not 1-D or holds NaN or infinity.

    A NaN score has no place in a ranking: argsort puts it last and tie detection does not see it, so the
    metrics used to return plausible but meaningless numbers for it. Every public metric now refuses it.
    """
    a = np.asarray(v, dtype=float)
    if a.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {a.shape}")
    bad = ~np.isfinite(a)
    if bad.any():
        raise ValueError(f"{name} holds {int(bad.sum())} non-finite value(s) at index {np.flatnonzero(bad).tolist()}")
    return a


def _pair(x, y, names=("x", "y")) -> tuple[np.ndarray, np.ndarray]:
    """Two finite 1-D arrays of the same length (see :func:`_finite`)."""
    a, b = _finite(names[0], x), _finite(names[1], y)
    if a.shape != b.shape:
        raise ValueError(f"{names[0]} and {names[1]} differ in length: {a.size} vs {b.size}")
    return a, b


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
    """Spearman rank correlation with tied values given average ranks; NaN if either side is constant.

    With two untied policies, matching orders give +1 and opposite orders give -1.
    Raises ValueError for unequal lengths or non-finite scores, including NaN.
    """
    x, y = _pair(x, y)
    rx, ry = _average_ranks(x), _average_ranks(y)
    if np.ptp(rx) == 0 or np.ptp(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def pearson(x, y) -> float:
    """Pearson correlation; NaN (without a NumPy warning) if either side is constant.

    Constant means all values equal (max == min). ``std() == 0`` missed constants such as ``[0.4, 0.4, 0.4]``,
    whose computed standard deviation is a rounding error above zero, and returned about 0 for them (issue #484).
    """
    x, y = _pair(x, y)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def kendall_tau_b(x, y) -> float:
    """Kendall's tau-b (tie-corrected, as scipy.stats.kendalltau). NaN if either side is constant.

    With two untied policies, matching orders give +1 and opposite orders give -1.
    Raises ValueError for unequal lengths or non-finite scores, including NaN.
    """
    x, y = _pair(x, y)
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
    score = _finite("score", score)
    label = np.asarray(label, dtype=bool)
    if label.shape != score.shape:
        raise ValueError(f"score and label differ in length: {score.size} vs {label.size}")
    n_pos, n_neg = int(label.sum()), int((~label).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = _average_ranks(score) + 1
    return float((r[label].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def pairwise_agreement(true, pred, tol: float = 0.0) -> float:
    """Share of policy pairs that the prediction orders like the truth.

    Pairs whose true scores differ by ``tol`` or less are treated as ties and left out, so near-tied policies
    (which even physics cannot order reliably) do not count either way. NaN if no pair is left.
    With two policies, the single eligible pair scores 1 for agreement and 0 for a reversal or predicted tie.
    Raises ValueError for non-finite scores, including NaN, before filtering pairs.
    """
    true, pred = _pair(true, pred, ("true", "pred"))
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

    For two policies, a correct order costs zero, a reversal costs the true score gap and a predicted
    tie costs half that gap. Raises ValueError for non-finite scores, including NaN.
    """
    true, pred = _pair(true, pred, ("true", "pred"))
    n = len(true)
    worst = []
    for i in range(n):
        v = [abs(true[i] - true[j]) for j in range(n) if (pred[i] < pred[j]) != (true[i] < true[j])]
        worst.append(max(v) if v else 0.0)
    return float(np.mean(worst))


def percentile_ci(values, level: float = 0.95) -> list[float] | None:
    """Percentile interval of bootstrap ``values``: ``[lo, hi]`` covering ``level``, NaNs ignored; None if no
    finite value. The interval every benchmark script reports (issue #434)."""
    v = np.asarray(values, dtype=float).ravel()
    v = v[np.isfinite(v)]
    if v.size == 0:
        return None
    a = 100 * (1 - level) / 2
    return [float(np.percentile(v, a)), float(np.percentile(v, 100 - a))]


def success_rate_mae(true, pred) -> float:
    """Mean absolute error between true and predicted per-policy success rates (or any per-policy scores)."""
    true, pred = _pair(true, pred, ("true", "pred"))
    if true.size == 0:
        raise ValueError("no policies")
    return float(np.mean(np.abs(true - pred)))


def simpler_metrics(rows: list[dict], env_id: str | None = None, exclude=()) -> dict:
    """Ranking fidelity in the units of real-vs-sim evaluation papers (SIMPLER, Li et al. 2024): every metric on
    per-policy success rates (final coverage at least the task's threshold), physics against the world model.

    Returns ``spearman``, ``kendall_tau_b``, ``pearson``, ``mmrv`` and ``success_rate_mae`` with the policies and
    both sets of success rates. ``rows`` are the ``policies`` of a Fidelity result; ``exclude`` drops policies by
    name (for example ``TRIVIAL_POLICIES``).
    """
    thr = success_coverage(env_id)
    kept = [r for r in rows if r["policy"] not in set(exclude)]
    if len(kept) < 2:
        raise ValueError("need at least two policies")
    g = np.array([np.mean(np.asarray(r["gt_final_coverage_per_seed"], float) >= thr) for r in kept])
    w = np.array([np.mean(np.asarray(r["wm_final_coverage_per_seed"], float) >= thr) for r in kept])
    return {"basis": "success rate", "success_threshold": thr, "policies": [r["policy"] for r in kept],
            "true_success_rate": g.tolist(), "predicted_success_rate": w.tolist(),
            "spearman": spearman(g, w), "kendall_tau_b": kendall_tau_b(g, w), "pearson": pearson(g, w),
            "mmrv": mmrv(g, w), "success_rate_mae": success_rate_mae(g, w)}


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


def _pee_core(gt, wm, n_rep: int, rng, metric):
    n = gt.shape[1]
    half = n // 2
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
    return (int(hit[0] + 1) if hit.size else None), half, wm_mean, phys, curve


def physics_episode_equivalent(gt, wm, exclude_rows=None, n_rep: int = 300, seed: int = 0, metric=None,
                               n_boot: int = 0, boot_rep: int = 50) -> dict:
    """How many physics episodes per policy the world model's ranking is worth.

    ``gt`` and ``wm`` are (policies x start states) arrays of final scores from the same start states.
    In each repetition the start states are split in two random halves A and B. The truth is the policies'
    mean physics score on A. The world model scores all of B (imagined episodes are cheap); ``physics-n``
    scores ``n`` start states drawn from B, the same ones for every policy. The physics-episode equivalent
    (PEE) is the smallest ``n`` whose average ``metric`` (Spearman by default) to the truth reaches the
    world model's average. The truth is itself noisy, but it penalises both sides in the same way.

    ``exclude_rows`` drops rows (for example the trivial anchors) before the analysis. Returns ``pee`` (None
    if the world model beats every ``n`` up to half the start states, see ``pee_lower_bound``), the world
    model's average metric, the physics curve and its 2.5-97.5% band over repetitions. A world model whose
    errors are bias, not noise, gets a small PEE however many imagined episodes it runs: averaging more
    imagined episodes does not remove bias.

    ``n_boot > 0`` adds ``pee_ci95``: start states are resampled with replacement ``n_boot`` times and the PEE
    is recomputed (``boot_rep`` repetitions each); the interval is the 2.5th to 97.5th percentile, with a
    bound of None where it lies beyond half the start states (censored), and ``crossing_probability`` is the
    share of resamples whose PEE is defined. It describes start-state sampling, not variation between
    world-model training seeds. A resampled start state can land in both halves, which makes physics and the
    world model look slightly better alike, so read the interval as approximate.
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
    rng = np.random.default_rng(seed)
    pee, half, wm_mean, phys, curve = _pee_core(gt, wm, n_rep, rng, metric)
    out = {"pee": pee, "pee_lower_bound": int(half), "wm_metric": wm_mean,
           "physics_curve": [float(v) for v in phys], "n_rep": int(n_rep),
           "physics_curve_ci95": [[float(v) for v in np.nanpercentile(curve, 2.5, 0)],
                                  [float(v) for v in np.nanpercentile(curve, 97.5, 0)]]}
    if n_boot > 0:
        brng = np.random.default_rng(seed + 1)
        vals = []
        for _ in range(n_boot):
            idx = brng.integers(0, n, n)
            p, *_ = _pee_core(gt[:, idx], wm[:, idx], boot_rep, brng, metric)
            vals.append(half + 1 if p is None else p)
        v = np.array(vals)
        lo, hi = (int(np.percentile(v, q, method="lower" if q < 50 else "higher")) for q in (2.5, 97.5))
        out |= {"pee_ci95": [lo if lo <= half else None, hi if hi <= half else None],
                "crossing_probability": float(np.mean(v <= half)), "n_boot": int(n_boot), "boot_rep": int(boot_rep)}
    return out


def pee_text(pee: dict) -> str:
    """A physics-episode equivalent for people to read: the point estimate always with its interval.

    The point alone suggests more precision than the start states give (intervals are often censored at half the
    start states), so the 95% interval and the share of resamples where the world model is reached at all are
    appended whenever the result holds them."""
    lb = pee.get("pee_lower_bound")
    if pee.get("pee") is not None:
        txt = f"about {pee['pee']}"
    elif lb is not None:
        txt = f"more than {lb}"
    else:
        return "n/a"
    ci = pee.get("pee_ci95")
    if ci:
        hi = f"more than {lb}" if ci[1] is None else str(ci[1])
        txt += f" (95% interval {hi}" if ci[0] is None else f" (95% interval {ci[0]} to {hi}"
        if pee.get("crossing_probability") is not None:
            txt += f", reached in {100 * pee['crossing_probability']:.0f}% of resamples"
        txt += ")"
    return txt


def ppi_mean(gt_paired, wm_paired, wm_all, lam: float | None = None, cross_fit: bool = False,
             n_boot: int = 0, seed: int = 0) -> dict:
    """Prediction-powered estimate of a policy's mean score (PPI++, Angelopoulos et al. 2023).

    ``gt_paired`` and ``wm_paired`` are physics and imagined scores on the same ``n`` start states;
    ``wm_all`` are imagined scores on all ``N`` start states (cheap). The estimate is
    ``lam * mean(wm_all) + mean(gt_paired - lam * wm_paired)``: unbiased for the physics mean for any fixed
    ``lam``, and with lower variance than ``mean(gt_paired)`` when episode scores of the two agree. ``lam``
    defaults to the variance-optimal value fitted on the pairs, clipped to [0, 1] (0 = physics only).

    Returns the estimate, ``lam``, and the variance ratio implied by the pairs (physics-only variance over
    the estimate's; above 1 means the world model saves physics episodes). On Modo's Push-T files the
    per-episode correlation of physics and imagined coverage is only about 0.2 to 0.5, so the saving is small.

    The unbiasedness above holds for a fixed ``lam``; a ``lam`` fitted on the same pairs it is applied to is
    not covered by that argument. ``cross_fit=True`` fits ``lam`` on one half of the pairs and applies it to
    the other half, then swaps the halves and averages, so each half's estimate uses a ``lam`` chosen without
    its own data. ``n_boot > 0`` adds ``ci95``: a percentile interval from resampling the pairs (and the
    imagined-only scores) and repeating the whole procedure, the fit of ``lam`` included. The default
    (``cross_fit=False``, no interval) reproduces stored numbers.
    """
    g, w, wa = (np.asarray(v, dtype=float).ravel() for v in (gt_paired, wm_paired, wm_all))
    if g.shape != w.shape:
        raise ValueError(f"paired arrays differ in length: {g.size} vs {w.size}")
    n, big_n = g.size, wa.size
    if n < 2:
        raise ValueError("need at least two paired episodes")
    fixed_lam = lam

    def fit(gg, ww) -> float:
        vw = np.var(ww, ddof=1) if ww.size > 1 else 0.0
        return 0.0 if vw == 0 else float(np.clip(np.cov(gg, ww)[0, 1] / vw, 0.0, 1.0))

    def estimate(gg, ww, wwa) -> tuple[float, float]:
        if fixed_lam is not None:
            return float(fixed_lam * wwa.mean() + np.mean(gg - fixed_lam * ww)), float(fixed_lam)
        if not cross_fit or gg.size < 4:
            lm = fit(gg, ww)
            return float(lm * wwa.mean() + np.mean(gg - lm * ww)), lm
        half = gg.size // 2
        parts = [(slice(0, half), slice(half, None)), (slice(half, None), slice(0, half))]
        ests, lams = [], []
        for fit_idx, use_idx in parts:
            lm = fit(gg[fit_idx], ww[fit_idx])
            ests.append(lm * wwa.mean() + np.mean(gg[use_idx] - lm * ww[use_idx]))
            lams.append(lm)
        sizes = [gg.size - half, half]
        return float(np.average(ests, weights=sizes)), float(np.average(lams, weights=sizes))

    for name, arr in (("gt_paired", g), ("wm_paired", w), ("wm_all", wa)):
        _finite(name, arr)
    did_cross_fit = cross_fit and fixed_lam is None and n >= 4
    est, lam = estimate(g, w, wa)
    var_phys = np.var(g, ddof=1) / n
    var_ppi = np.var(g - lam * w, ddof=1) / n + lam ** 2 * np.var(wa, ddof=1) / big_n
    ratio = float(var_phys / var_ppi) if var_ppi > 0 else float("nan")
    out: dict = {"estimate": float(est), "lam": float(lam), "variance_ratio": ratio, "n_paired": int(n),
                 "n_wm": int(big_n), "cross_fit": bool(did_cross_fit)}
    if cross_fit and not did_cross_fit:
        # say why the requested cross-fit did not happen instead of reporting it as done
        out["cross_fit_reason"] = "lam was fixed" if fixed_lam is not None else f"n_paired={n} < 4: lam fitted in-sample"
    if n_boot > 0:
        rng = np.random.default_rng(seed)
        boots = []
        for _ in range(n_boot):
            i, j = rng.integers(0, n, n), rng.integers(0, big_n, big_n)
            boots.append(estimate(g[i], w[i], wa[j])[0])
        out["ci95"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
        out["n_boot"] = int(n_boot)
    return out


# ----------------------------------------------------------------------------- per-policy bias test (issue #247)

def holm(pvalues) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as given), each at most 1."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p, kind="stable")
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return [float(x) for x in adj]


def policy_bias(rows: list[dict], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0,
                gt_key: str = "gt_final_coverage_per_seed", wm_key: str = "wm_final_coverage_per_seed") -> dict | None:
    """Which policies does a world model systematically over- or under-rate?

    For each policy the per-start-state differences ``imagined - true`` are resampled over start states (the same
    resample for every policy, ``n_boot`` times, seeded). The policy's bias is their mean; its two-sided p-value is
    ``min(1, 2 * min(share of resampled means <= 0, share >= 0))`` with a +1 correction; p-values are Holm-adjusted
    over the policies, and a policy is significant when its adjusted p-value is below ``alpha``. Returns None when
    the rows have no per-start-state scores.
    """
    if not rows or any(gt_key not in r or wm_key not in r for r in rows):
        return None
    D = np.array([np.asarray(r[wm_key], float) - np.asarray(r[gt_key], float) for r in rows])
    n = D.shape[1]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (n_boot, n))
    boots = D[:, idx].mean(axis=2)                      # (policies, n_boot)
    p = [min(1.0, 2 * min((np.sum(b <= 0) + 1) / (n_boot + 1), (np.sum(b >= 0) + 1) / (n_boot + 1))) for b in boots]
    p_holm = holm(p)
    per: dict[str, dict] = {}
    for r, d, b, pv, ph in zip(rows, D, boots, p, p_holm):
        lo, hi = np.percentile(b, [2.5, 97.5])
        per[r["policy"]] = {"bias": float(d.mean()), "ci95": [float(lo), float(hi)], "p": float(pv),
                            "p_holm": ph, "significant": bool(ph < alpha)}
    return {"method": "paired bootstrap over start states of imagined minus true, Holm-adjusted", "alpha": alpha,
            "n_boot": int(n_boot), "seed": int(seed), "policies": per,
            "over_rated": [k for k, v in per.items() if v["significant"] and float(v["bias"]) > 0],
            "under_rated": [k for k, v in per.items() if v["significant"] and float(v["bias"]) < 0]}


def bias_lines(block: dict | None) -> list[str]:
    """A short plain-language report of a ``policy_bias`` block."""
    if not block:
        return ["Per-policy bias: not available (no per-start-state scores)."]
    lines = [f"Per-policy bias (imagined minus true, Holm-adjusted at alpha {block['alpha']}):"]
    for name, v in sorted(block["policies"].items(), key=lambda kv: kv[1]["p_holm"]):
        flag = ("over-rated" if v["bias"] > 0 else "under-rated") if v["significant"] else "not significant"
        lines.append(f"  {name:28s} {v['bias']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]  "
                     f"p_holm {v['p_holm']:.3f}  {flag}")
    return lines


# ----------------------------------------------------------------------------- pool difficulty (issue #246)

NEAR_TIE = 0.02   # true mean coverages this close count as a near tie


def pool_difficulty(gt, wm_means=None, tie: float = NEAR_TIE, n_boot: int = 500, seed: int = 0) -> dict:
    """How hard a policy pool is to rank, from its (policies x start states) true scores ``gt``.

    * ``true_spread_std`` and ``true_spread_range``: spread of the policies' mean true scores;
    * ``near_tie_share``: share of policy pairs whose mean true scores differ by at most ``tie``;
    * ``noisy_oracle_spearman``: mean Spearman between the pool's mean true scores and those of a bootstrap
      resample of its start states, i.e. the agreement reached by an evaluator whose only error is the per-episode
      noise of physics at this number of start states (1 for a pool of clearly separated policies, lower with
      near ties);
    * with ``wm_means`` (a model's mean imagined scores, same order): ``spearman_relative_to_noisy_oracle``, the
      model's Spearman divided by ``noisy_oracle_spearman`` (None when that is not positive), a difficulty-adjusted
      ranking score comparable across pools.
    """
    G = np.asarray(gt, dtype=float)
    if G.ndim != 2 or G.shape[0] < 2:
        raise ValueError(f"need a (policies, start states) array with at least 2 policies, got {G.shape}")
    g = G.mean(1)
    n_pol, n = G.shape
    i, j = np.triu_indices(n_pol, 1)
    rng = np.random.default_rng(seed)
    boots = [spearman(g, G[:, rng.integers(0, n, n)].mean(1)) for _ in range(n_boot)]
    ref = float(np.nanmean(boots)) if not np.all(np.isnan(boots)) else None
    out = {"n_policies": int(n_pol), "n_start_states": int(n), "true_spread_std": float(g.std(ddof=1)),
           "true_spread_range": float(g.max() - g.min()), "near_tie_threshold": tie,
           "near_tie_share": float(np.mean(np.abs(g[i] - g[j]) <= tie)), "noisy_oracle_spearman": ref,
           "n_boot": int(n_boot)}
    if wm_means is not None:
        rho = spearman(g, np.asarray(wm_means, dtype=float))
        out["spearman"] = None if np.isnan(rho) else float(rho)
        out["spearman_relative_to_noisy_oracle"] = (None if ref is None or ref <= 0 or np.isnan(rho)
                                                    else float(rho / ref))
    return out


def pool_difficulty_of_rows(rows: list[dict], exclude=TRIVIAL_POLICIES) -> dict | None:
    """``pool_difficulty`` on the core pool of a result's rows (None without per-start-state scores or with fewer
    than 3 core policies)."""
    kept = [r for r in rows if r["policy"] not in set(exclude)]
    if len(kept) < 3 or any("gt_final_coverage_per_seed" not in r for r in kept):
        return None
    G = np.array([r["gt_final_coverage_per_seed"] for r in kept], dtype=float)
    return {"pool": "core", **pool_difficulty(G, [r["wm_final_coverage"] for r in kept])}

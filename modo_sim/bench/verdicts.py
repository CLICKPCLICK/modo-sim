"""Per-episode verdict agreement: does the world model call each episode pass or fail as physics does?

A ranking score (Spearman, MMRV) can be high while single episodes are judged wrongly, because errors in
opposite directions cancel in a policy's mean. These metrics look at every (policy, start state) episode.

All rates are fractions in [0, 1]. A rate whose denominator is zero (for example the false-pass rate when
physics never fails) is ``None``, not 0, so it cannot be mistaken for a perfect score.
"""

from __future__ import annotations

import numpy as np


def _rate(num: int, den: int) -> float | None:
    return float(num / den) if den else None


def verdict_agreement(gt_pass, wm_pass) -> dict:
    """Agreement between two equal-length sequences of pass/fail verdicts (physics first).

    Returns the confusion counts, raw agreement, the agreement expected by chance from the two pass rates,
    Cohen's kappa, the false-pass rate (world model passes an episode that fails in physics, over physics
    failures), the false-fail rate (world model fails an episode that passes in physics, over physics passes),
    and the signed pass-rate bias (world model minus physics; positive means optimistic).
    """
    g = np.asarray(gt_pass, dtype=bool).ravel()
    w = np.asarray(wm_pass, dtype=bool).ravel()
    if g.shape != w.shape:
        raise ValueError(f"verdict arrays differ in length: {g.size} vs {w.size}")
    n = int(g.size)
    tp = int(np.sum(g & w))
    tn = int(np.sum(~g & ~w))
    fp = int(np.sum(~g & w))  # false pass
    fn = int(np.sum(g & ~w))  # false fail
    out = {"n_episodes": n, "both_pass": tp, "both_fail": tn, "false_pass": fp, "false_fail": fn}
    if n == 0:
        return out | {"agreement": None, "chance_agreement": None, "kappa": None, "false_pass_rate": None,
                      "false_fail_rate": None, "gt_pass_rate": None, "wm_pass_rate": None, "pass_rate_bias": None}
    pg, pw = g.mean(), w.mean()
    po = (tp + tn) / n
    pe = pg * pw + (1 - pg) * (1 - pw)
    kappa = None if pe >= 1.0 else float((po - pe) / (1 - pe))  # undefined when both call every episode the same
    return out | {"agreement": float(po), "chance_agreement": float(pe), "kappa": kappa,
                  "false_pass_rate": _rate(fp, fp + tn), "false_fail_rate": _rate(fn, fn + tp),
                  "gt_pass_rate": float(pg), "wm_pass_rate": float(pw), "pass_rate_bias": float(pw - pg)}


def _auroc(scores, labels) -> float | None:
    """Probability that a random physics pass scores above a random physics fail (ties count half)."""
    s = np.asarray(scores, dtype=float).ravel()
    y = np.asarray(labels, dtype=bool).ravel()
    pos, neg = s[y], s[~y]
    if pos.size == 0 or neg.size == 0:
        return None
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    allv = np.concatenate([pos, neg])[order]
    ranks = np.empty(allv.size)
    i = 0
    while i < allv.size:  # average ranks over ties
        j = i
        while j + 1 < allv.size and allv[j + 1] == allv[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(allv.size)
    r[order] = ranks
    return float((r[:pos.size].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


def extra_verdict_metrics(v: dict) -> dict:
    """Balanced accuracy and Matthews correlation from the confusion counts of ``verdict_agreement``."""
    tp, tn, fp, fn = v["both_pass"], v["both_fail"], v["false_pass"], v["false_fail"]
    fpr, ffr = v.get("false_pass_rate"), v.get("false_fail_rate")
    bal = None if fpr is None or ffr is None else float(1 - (fpr + ffr) / 2)
    den = float(np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = float((tp * tn - fp * fn) / den) if den > 0 else None
    return {"balanced_accuracy": bal, "mcc": mcc}


# Below this Cohen's kappa a model's single-episode pass/fail calls disagree with physics too often to be used on
# their own; modo-eval then says the model is for ranking policies only (see docs/benchmark/metrics.md).
WEAK_KAPPA = 0.6
VERDICT_CI_METRICS = ("kappa", "mcc", "balanced_accuracy", "false_fail_rate", "false_pass_rate")


def verdict_intervals(G: list, W: list, n_boot: int = 1000, seed: int = 0, level: float = 0.95) -> dict | None:
    """Bootstrap intervals for the verdict metrics, resampling start states as clusters.

    ``G`` and ``W`` hold one boolean array per policy, all over the same start states in the same order. One
    resample draws start states with replacement and keeps every policy's episode on each drawn start state
    together, because the episodes of one start state share its layout and are not independent. Resamples
    where a metric is undefined (for example kappa when every verdict is the same) are left out of that
    metric's interval and counted in ``n_dropped``. Returns None when the policies cover different start states.
    """
    lengths = {len(g) for g in G} | {len(w) for w in W}
    if len(lengths) != 1 or not G:
        return None
    n = lengths.pop()
    if n < 2:
        return None
    Gm, Wm = np.stack(G), np.stack(W)                       # (policies, start states)
    rng = np.random.default_rng(seed)
    vals: dict[str, list[float]] = {k: [] for k in VERDICT_CI_METRICS}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        v = verdict_agreement(Gm[:, idx].ravel(), Wm[:, idx].ravel())
        v |= extra_verdict_metrics(v)
        for k in VERDICT_CI_METRICS:
            if v[k] is not None:
                vals[k].append(float(v[k]))
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    out: dict = {k: ([float(np.percentile(x, lo)), float(np.percentile(x, hi))] if x else None)
                 for k, x in vals.items()}
    out |= {"n_boot": n_boot, "level": level, "resample": "start states (clusters of all policies' episodes)",
            "n_dropped": {k: n_boot - len(x) for k, x in vals.items()}}
    return out


def deployment_regret(gt_means, wm_means) -> dict:
    """True-score loss from deploying the world model's top policy instead of the true best one.

    Ties in the world model's scores are broken against it (the worse true policy), as in Viola (2026).
    """
    g = np.asarray(gt_means, dtype=float)
    w = np.asarray(wm_means, dtype=float)
    top = np.flatnonzero(w == w.max())
    pick = top[np.argmin(g[top])]
    return {"regret": float(g.max() - g[pick]), "picked": int(pick), "best": int(np.argmax(g))}


def verdicts_from_rows(rows: list[dict], gt_key: str, wm_key: str, threshold: float | None = None) -> dict | None:
    """Verdict agreement over all episodes of all policies, plus one entry per policy.

    Also ``weak`` (kappa below ``WEAK_KAPPA`` or undefined) and ``ci95``: start-state cluster bootstrap
    intervals for kappa, MCC, balanced accuracy and the false-fail and false-pass rates.

    ``gt_key``/``wm_key`` name per-seed lists in each row. With ``threshold`` the values are scores and an
    episode passes when its score is at least the threshold; without it they are already 0/1 verdicts.
    Returns None if the rows carry no per-seed values (older result files).
    """
    if not rows or any(gt_key not in r or wm_key not in r for r in rows):
        return None

    def to_pass(v):
        a = np.asarray(v, dtype=float)
        return a >= threshold if threshold is not None else a > 0.5

    G = [to_pass(r[gt_key]) for r in rows]
    W = [to_pass(r[wm_key]) for r in rows]
    overall = verdict_agreement(np.concatenate(G), np.concatenate(W))
    per_policy = {}
    for r, g, w in zip(rows, G, W):
        v = verdict_agreement(g, w)
        per_policy[r["policy"]] = {k: v[k] for k in ("agreement", "false_pass_rate", "false_fail_rate",
                                                      "pass_rate_bias")}
    out = overall | extra_verdict_metrics(overall) | {"per_policy": per_policy}
    out["weak"] = overall["kappa"] is None or overall["kappa"] < WEAK_KAPPA
    ci = verdict_intervals(G, W)
    if ci is not None:
        out["ci95"] = ci
    if threshold is not None:
        out["threshold"] = threshold
        scores = np.concatenate([np.asarray(r[wm_key], dtype=float) for r in rows])
        out["auroc"] = _auroc(scores, np.concatenate(G))
    gm = [float(np.mean(np.asarray(r[gt_key], dtype=float))) for r in rows]
    wmn = [float(np.mean(np.asarray(r[wm_key], dtype=float))) for r in rows]
    dr = deployment_regret(gm, wmn)
    out["deployment_regret"] = dr["regret"]
    out["deployed_policy"] = rows[dr["picked"]]["policy"]
    out["best_policy"] = rows[dr["best"]]["policy"]
    return out


# Which per-start-state coverage a verdict reads (issue #238). "final" is the benchmark's verdict: the episode passes
# when its final coverage reaches the threshold. "ever" is optional: it passes when coverage reached the threshold at
# any step, as LeRobot and many papers count success. It needs rows with ``*_max_coverage_per_seed``.
VERDICT_COLUMNS = {"final": ("gt_final_coverage_per_seed", "wm_final_coverage_per_seed"),
                   "ever": ("gt_max_coverage_per_seed", "wm_max_coverage_per_seed")}


def verdicts_by(rows: list[dict], verdict: str = "final", threshold: float | None = None) -> dict | None:
    """``verdicts_from_rows`` for a named verdict (``final`` or ``ever``); threshold defaults to ``SUCCESS_COVERAGE``.

    Returns None when the rows lack that verdict's per-seed values (older result files have no ``ever`` values).
    """
    if verdict not in VERDICT_COLUMNS:
        raise ValueError(f"unknown verdict {verdict!r}; expected one of {sorted(VERDICT_COLUMNS)}")
    if threshold is None:
        from modo_sim.bench.metrics import SUCCESS_COVERAGE

        threshold = SUCCESS_COVERAGE
    out = verdicts_from_rows(rows, *VERDICT_COLUMNS[verdict], threshold)
    if out is not None:
        out["verdict"] = verdict
    return out


STEP_KEYS = ("step_coverage_abs_error_per_seed", "gt_steps_to_success_per_seed", "wm_steps_to_success_per_seed")


def step_level(rows: list[dict]) -> dict | None:
    """Step-level evaluation (issue #473): does the model predict coverage over time, not just at the end?

    From the per-seed step-level values of a result's rows: the mean absolute per-step coverage error (overall and
    per policy), and how well the model predicts *when* an episode succeeds. Steps to success are censored at
    ``horizon + 1`` for episodes that never succeed, so Spearman over episodes ranks a late success above a
    never. Returns None when the rows lack step-level values (results written before #473)."""
    from modo_sim.bench.metrics import spearman

    if not rows or not all(all(k in r for k in STEP_KEYS) for r in rows):
        return None
    err = np.concatenate([r["step_coverage_abs_error_per_seed"] for r in rows])
    g = np.concatenate([r["gt_steps_to_success_per_seed"] for r in rows])
    w = np.concatenate([r["wm_steps_to_success_per_seed"] for r in rows])
    never = float(max(g.max(), w.max()))
    both = (g < never) & (w < never)
    gm = [float(np.mean(r["gt_steps_to_success_per_seed"])) for r in rows]
    wm = [float(np.mean(r["wm_steps_to_success_per_seed"])) for r in rows]

    def rho(a, b):
        v = spearman(a, b) if len(a) >= 2 else float("nan")
        return None if not np.isfinite(v) else float(v)

    return {"step_coverage_abs_error": float(err.mean()),
            "per_policy": {r["policy"]: float(np.mean(r["step_coverage_abs_error_per_seed"])) for r in rows},
            "steps_to_success": {
                "spearman_episodes": rho(g, w), "spearman_policies": rho(gm, wm),
                "episodes": int(len(g)), "both_succeed": int(both.sum()),
                "mean_abs_gap_when_both_succeed": float(np.mean(np.abs(g[both] - w[both]))) if both.any() else None}}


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

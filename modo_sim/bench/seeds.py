"""Intervals that include training-seed variance (two-level bootstrap).

A headline such as "Spearman 0.97 over three seeds" mixes two sources of noise: which start states were
drawn, and which world model came out of training. ``bootstrap_ci`` in ``fidelity`` resamples start states
for one model only. This module resamples both, in two levels:

1. draw world-model seeds (whole result files) with replacement;
2. draw start states with replacement, the same draw for every policy and every chosen model (paired design).

The statistic is the mean over the drawn models of each model's score, which is what a "mean over seeds"
headline reports. With few seeds (3 is common here) the first level is coarse; the interval is still wider
and more honest than one that ignores seed variance, and ``n_models`` is reported so readers can judge it.
Resamples where a score is undefined (for example Spearman when every policy ties) are dropped and counted.
"""

from __future__ import annotations

import numpy as np

from modo_sim.bench.metrics import mmrv, spearman

STATS = ("spearman", "mmrv", "mean_abs_gap")


def _matrices(result: dict, gt_key: str, wm_key: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    rows = result["policies"]
    names = [r["policy"] for r in rows]
    G = np.array([r[gt_key] for r in rows], dtype=float)
    W = np.array([r[wm_key] for r in rows], dtype=float)
    return names, G, W


def _scores(g: np.ndarray, w: np.ndarray) -> dict:
    s = spearman(g, w) if np.std(g) > 0 and np.std(w) > 0 else np.nan
    return {"spearman": s, "mmrv": mmrv(g, w), "mean_abs_gap": float(np.abs(g - w).mean())}


def seed_bootstrap(results: list[dict], gt_key: str = "gt_final_coverage_per_seed",
                   wm_key: str = "wm_final_coverage_per_seed", n_boot: int = 2000, seed: int = 0,
                   level: float = 0.95) -> dict:
    """Two-level bootstrap over world-model seeds and start states.

    ``results`` are Fidelity result dicts (``{"summary", "policies"}``) for the same benchmark run with
    different world-model training seeds: same policies in the same order and the same start states.
    """
    if len(results) < 1:
        raise ValueError("need at least one result")
    mats = [_matrices(r, gt_key, wm_key) for r in results]
    names0, G0, _ = mats[0]
    for names, G, _ in mats[1:]:
        if names != names0:
            raise ValueError("results list different policies (or a different order)")
        if G.shape != G0.shape:
            raise ValueError("results use a different number of start states")
    n_models, n_starts = len(mats), G0.shape[1]

    point_each = [_scores(G.mean(1), W.mean(1)) for _, G, W in mats]
    point = {k: float(np.nanmean([p[k] for p in point_each])) for k in STATS}
    seed_sd = {k: (float(np.nanstd([p[k] for p in point_each], ddof=1)) if n_models > 1 else None) for k in STATS}

    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {k: [] for k in STATS}
    dropped = {k: 0 for k in STATS}
    for _ in range(n_boot):
        models = rng.integers(0, n_models, n_models)
        idx = rng.integers(0, n_starts, n_starts)
        per = [_scores(mats[m][1][:, idx].mean(1), mats[m][2][:, idx].mean(1)) for m in models]
        for k in STATS:
            vals = [p[k] for p in per]
            if any(np.isnan(v) for v in vals):
                dropped[k] += 1
                continue
            draws[k].append(float(np.mean(vals)))
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    ci = {k: ([float(np.percentile(draws[k], lo)), float(np.percentile(draws[k], hi))] if draws[k] else None)
          for k in STATS}
    return {"point": point, "per_model": point_each, "seed_sd": seed_sd, "ci": ci, "n_dropped": dropped,
            "n_models": n_models, "n_starts": n_starts, "n_policies": len(names0), "n_boot": n_boot, "level": level}

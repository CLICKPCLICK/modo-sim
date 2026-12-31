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

Before resampling, ``check_paired`` makes sure the files really are one paired run: same task, protocol,
horizon, split, start states, physics build, metric version and policy pool, and identical ground-truth
outcomes (the physics side does not depend on the world model, so any difference means the files did not
share their start states or policies). Only the world model may differ. ``pool="core"`` drops the two
anchor policies (``random`` and ``hold``), as the core metrics of Protocol 1.0 do.
"""

from __future__ import annotations

import numpy as np

from modo_sim.bench.metrics import TRIVIAL_POLICIES, mmrv, spearman

STATS = ("spearman", "mmrv", "mean_abs_gap")
# Summary fields that must agree between the files of one paired run. A field missing from every file is
# reported as unchecked; missing from some files only is an error, because the files then differ in origin.
SIGNATURE_FIELDS = ("env_id", "protocol", "protocol_version", "horizon", "split", "first_seed", "seeds",
                    "seed_list", "start", "mujoco_version", "metrics_version", "track")
ANCHORS = TRIVIAL_POLICIES


def check_paired(results: list[dict], gt_key: str = "gt_final_coverage_per_seed") -> dict:
    """Raise ``ValueError`` unless ``results`` are one paired run that differs only in the world model.

    Returns ``{"checked": [...], "unchecked": [...]}`` naming the summary fields that were compared and those
    that no file records.
    """
    summaries = [r.get("summary", {}) for r in results]
    checked, unchecked = [], []
    for key in SIGNATURE_FIELDS:
        present = [key in s for s in summaries]
        if not any(present):
            unchecked.append(key)
            continue
        if not all(present):
            raise ValueError(f"summary field {key!r} is recorded in some results but not others")
        values = [s[key] for s in summaries]
        if any(v != values[0] for v in values[1:]):
            raise ValueError(f"results differ in summary field {key!r}: {values}")
        checked.append(key)
    names = [[p["policy"] for p in r["policies"]] for r in results]
    if any(n != names[0] for n in names[1:]):
        raise ValueError("results list different policies (or a different order)")
    checked.append("policies")
    for fp in ("policy_sha256", "checkpoint_sha256"):
        rows = [[p.get(fp) for p in r["policies"]] for r in results]
        if any(any(v is not None for v in row) for row in rows):
            if any(row != rows[0] for row in rows[1:]):
                raise ValueError(f"results use different policy checkpoints ({fp} differs)")
            checked.append(fp)
    G = [np.array([p[gt_key] for p in r["policies"]], dtype=float) for r in results]
    if any(g.shape != G[0].shape for g in G[1:]):
        raise ValueError("results use a different number of start states")
    if any(not np.array_equal(g, G[0], equal_nan=True) for g in G[1:]):
        raise ValueError("ground-truth outcomes differ between results: not the same start states, policies "
                         "or physics, so they cannot be paired")
    checked.append(gt_key)
    return {"checked": checked, "unchecked": unchecked}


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
                   level: float = 0.95, pool: str = "all") -> dict:
    """Two-level bootstrap over world-model seeds and start states.

    ``results`` are Fidelity result dicts (``{"summary", "policies"}``) for the same benchmark run with
    different world-model training seeds; ``check_paired`` rejects anything else. ``pool`` is ``"all"``
    (every policy) or ``"core"`` (without the ``random`` and ``hold`` anchors).
    """
    if len(results) < 1:
        raise ValueError("need at least one result")
    if pool not in ("all", "core"):
        raise ValueError(f"pool must be 'all' or 'core', not {pool!r}")
    paired = check_paired(results, gt_key)
    mats = [_matrices(r, gt_key, wm_key) for r in results]
    if pool == "core":
        keep = [i for i, n in enumerate(mats[0][0]) if n not in ANCHORS]
        mats = [([names[i] for i in keep], G[keep], W[keep]) for names, G, W in mats]
    names0, G0, _ = mats[0]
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
            "n_models": n_models, "n_starts": n_starts, "n_policies": len(names0), "n_boot": n_boot, "level": level,
            "pool": pool, "policies": names0, "paired_check": paired,
            "resampling": "level 1: world-model result files; level 2: start states, shared by all policies and models"}


VERDICT_STATS = ("kappa", "false_fail_rate", "false_pass_rate", "agreement")


def verdict_seed_bootstrap(results: list[dict], threshold: float | None = None,
                           gt_key: str = "gt_final_coverage_per_seed", wm_key: str = "wm_final_coverage_per_seed",
                           n_boot: int = 2000, seed: int = 0, level: float = 0.95, pool: str = "all") -> dict:
    """The same two-level bootstrap for per-episode verdicts (pass = final coverage at or above ``threshold``).

    Each resample draws world-model result files, then start states shared by every policy and model, pools
    the verdicts of all drawn episodes per model, and averages the per-model statistic. ``threshold``
    defaults to the task's success coverage. Resamples where a statistic is undefined (for example kappa when
    every drawn episode fails in physics) are dropped and counted.
    """
    from modo_sim.bench.metrics import success_coverage
    from modo_sim.bench.verdicts import verdict_agreement

    if pool not in ("all", "core"):
        raise ValueError(f"pool must be 'all' or 'core', not {pool!r}")
    paired = check_paired(results, gt_key)
    if threshold is None:
        threshold = success_coverage(results[0].get("summary", {}).get("env_id"))
    mats = [_matrices(r, gt_key, wm_key) for r in results]
    if pool == "core":
        keep = [i for i, n in enumerate(mats[0][0]) if n not in ANCHORS]
        mats = [([names[i] for i in keep], G[keep], W[keep]) for names, G, W in mats]
    n_models, n_starts = len(mats), mats[0][1].shape[1]

    def stats(G: np.ndarray, W: np.ndarray) -> dict:
        v = verdict_agreement(G >= threshold, W >= threshold)
        return {k: (np.nan if v[k] is None else float(v[k])) for k in VERDICT_STATS}

    per_model = [stats(G, W) for _, G, W in mats]
    point = {k: float(np.nanmean([p[k] for p in per_model])) for k in VERDICT_STATS}
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {k: [] for k in VERDICT_STATS}
    dropped = {k: 0 for k in VERDICT_STATS}
    for _ in range(n_boot):
        models = rng.integers(0, n_models, n_models)
        idx = rng.integers(0, n_starts, n_starts)
        per = [stats(mats[m][1][:, idx], mats[m][2][:, idx]) for m in models]
        for k in VERDICT_STATS:
            vals = [p[k] for p in per]
            if any(np.isnan(v) for v in vals):
                dropped[k] += 1
                continue
            draws[k].append(float(np.mean(vals)))
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    ci = {k: ([float(np.percentile(draws[k], lo)), float(np.percentile(draws[k], hi))] if draws[k] else None)
          for k in VERDICT_STATS}
    return {"point": point, "per_model": per_model, "ci": ci, "n_dropped": dropped, "threshold": threshold,
            "n_models": n_models, "n_starts": n_starts, "n_policies": len(mats[0][0]), "n_boot": n_boot,
            "level": level, "pool": pool, "paired_check": paired,
            "resampling": "level 1: world-model result files; level 2: start states, shared by all policies and models"}

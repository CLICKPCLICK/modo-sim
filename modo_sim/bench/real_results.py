# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Result files whose ground truth comes from logged real episodes instead of MuJoCo.

A real policy-ranking study runs each policy on a real robot from a set of logged start poses, measures the
outcome from video with a tracker, and runs the same policy inside a world model from the same real start. Its
result file keeps the layout of a Fidelity result, so ``modo-eval verify``, ``benchmarks/family_holdout.py``
and the other analysis scripts read it unchanged:

* ``policies``: one row per policy with ``gt_final_coverage_per_seed`` (the real outcomes, one per start pose)
  and ``wm_final_coverage_per_seed`` (the world model's), their means ``gt_final_coverage`` and
  ``wm_final_coverage``, and ``episodes``: one provenance record per start pose, in the same order;
* ``summary``: the ranking metrics, core metrics and episode verdicts, computed by the same functions as for
  simulated results (``modo_sim.bench.metrics``, ``modo_sim.bench.verdicts``), plus the fields below.

What differs from a simulated result::

    summary.ground_truth   "real" (simulated results have no such key)
    summary.start_pose_ids the logged start poses, in the order of every per-start-state list
    summary.seeds          the number of start poses (as in simulated files: entries per list)
    summary.protocol       absent: the Fidelity protocols define a MuJoCo ground truth, which this file has not
    rows[i].episodes[k]    {"start_pose_id", "video", "tracker", ...}: the real episode behind entry k of the
                           policy's per-start-state lists; any further keys (date, operator, notes) are kept

Every policy must cover the same start poses in the same order, so start states can be resampled as clusters
(``modo_sim.bench.verdicts.verdict_intervals``). ``validate`` lists every problem in a document;
``build`` makes a valid one from per-policy outcomes and provenance records.
"""

from __future__ import annotations

from typing import Any

import numpy as np

GROUND_TRUTH = "real"
EPISODE_KEYS = ("start_pose_id", "video", "tracker")
# Same text as fidelity.py writes, so verify compares the summary under the current metric definitions.
METRICS_VERSION = "v0.8.1: Spearman and Kendall tie-aware; MMRV tie rule as documented in mmrv()"


def is_real(result: Any) -> bool:
    """True for a result document whose ground truth is real episodes (``summary.ground_truth == "real"``)."""
    return isinstance(result, dict) and isinstance(result.get("summary"), dict) \
        and result["summary"].get("ground_truth") == GROUND_TRUTH


def summarize(rows: list[dict]) -> dict:
    """Ranking, core and verdict metrics of per-policy rows, as a simulated result's summary has them."""
    from modo_sim.bench.metrics import (
        SUCCESS_COVERAGE, core_metrics, kendall_tau_b, mmrv, pairwise_agreement, pearson, spearman,
    )
    from modo_sim.bench.verdicts import verdicts_from_rows

    gt = np.array([r["gt_final_coverage"] for r in rows], float)
    wm = np.array([r["wm_final_coverage"] for r in rows], float)
    out = {"n_policies": len(rows),
           "spearman": spearman(gt, wm), "pearson": pearson(gt, wm), "mean_abs_gap": float(np.abs(gt - wm).mean()),
           "mmrv": mmrv(gt, wm), "kendall_tau_b": kendall_tau_b(gt, wm), "pairwise_agreement": pairwise_agreement(gt, wm),
           "pairwise_agreement_tol0.02": pairwise_agreement(gt, wm, 0.02), "metrics_version": METRICS_VERSION,
           "core": core_metrics(rows)}
    v = verdicts_from_rows(rows, "gt_final_coverage_per_seed", "wm_final_coverage_per_seed", SUCCESS_COVERAGE)
    if v is not None:
        out["verdicts"] = v
    return out


def build(outcomes: dict[str, tuple[list[float], list[float]]], episodes: dict[str, list[dict]],
          start_pose_ids: list, world_model: str, env_id: str = "ModoPushT-v0", **extra: Any) -> dict:
    """A real-ground-truth result document.

    ``outcomes[policy] = (real final coverages, world-model final coverages)``, one value per start pose in the
    order of ``start_pose_ids``; ``episodes[policy]`` the provenance record of each of those real episodes.
    ``extra`` keys (dataset, robot, tracker version, hand-over description) are added to the summary.
    Raises ValueError if the result would not pass ``validate``.
    """
    rows = []
    for name, (g, w) in outcomes.items():
        g, w = [float(x) for x in g], [float(x) for x in w]
        rows.append({"policy": name, "gt_final_coverage": float(np.mean(g)) if g else float("nan"),
                     "wm_final_coverage": float(np.mean(w)) if w else float("nan"),
                     "gt_final_coverage_per_seed": g, "wm_final_coverage_per_seed": w,
                     "episodes": [dict(e) for e in episodes.get(name, [])]})
    summary: dict[str, Any] = {"world_model": world_model, "env_id": env_id, "ground_truth": GROUND_TRUTH,
                               "seeds": len(start_pose_ids), "start_pose_ids": list(start_pose_ids), **extra}
    result = {"summary": summary, "policies": rows}
    problems = validate(result)
    if problems:
        raise ValueError("invalid real-ground-truth result: " + "; ".join(problems))
    summary.update(summarize(rows))
    return result


def validate(result: Any) -> list[str]:
    """Problems with the real-ground-truth fields of a result document (empty when they are all right).

    The fields shared with simulated results (per-start-state lists, means, summary metrics) are checked by
    ``modo_sim.bench.verify``; this checks only what is specific to real ground truth.
    """
    if not is_real(result):
        return [f"summary.ground_truth must be {GROUND_TRUTH!r}"]
    s, rows = result["summary"], result.get("policies")
    errors: list[str] = []
    if "protocol" in s:
        errors.append("summary.protocol must be absent: the Fidelity protocols define a MuJoCo ground truth")
    ids = s.get("start_pose_ids")
    if not isinstance(ids, list) or not ids:
        return errors + ["summary.start_pose_ids must be a non-empty list"]
    if len(set(map(str, ids))) != len(ids):
        errors.append("summary.start_pose_ids has repeated ids")
    if s.get("seeds") != len(ids):
        errors.append(f"summary.seeds is {s.get('seeds')!r} but there are {len(ids)} start poses")
    if not isinstance(rows, list) or not rows:
        return errors + ["policies must be a non-empty list"]
    for r in rows:
        name = r.get("policy") if isinstance(r, dict) else None
        if not isinstance(r, dict):
            errors.append("a policy row is not an object")
            continue
        for key in ("gt_final_coverage_per_seed", "wm_final_coverage_per_seed"):
            lst = r.get(key)
            if not isinstance(lst, list) or len(lst) != len(ids):
                errors.append(f"{name}: {key} must have one value per start pose ({len(ids)})")
        eps = r.get("episodes")
        if not isinstance(eps, list) or len(eps) != len(ids):
            errors.append(f"{name}: episodes must have one record per start pose ({len(ids)})")
            continue
        for k, (e, sid) in enumerate(zip(eps, ids)):
            if not isinstance(e, dict):
                errors.append(f"{name}: episode {k} is not an object")
                continue
            missing = [key for key in EPISODE_KEYS if key not in e]
            if missing:
                errors.append(f"{name}: episode {k} lacks {', '.join(missing)}")
                continue
            if str(e["start_pose_id"]) != str(sid):
                errors.append(f"{name}: episode {k} is start pose {e['start_pose_id']!r} but entry {k} of "
                              f"summary.start_pose_ids is {sid!r}")
            for key in ("video", "tracker"):
                if not isinstance(e[key], str) or not e[key]:
                    errors.append(f"{name}: episode {k} {key} must be a non-empty string")
    return errors

# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Recompute a Fidelity result file's summary from its per-start-state data and report any mismatch.

    modo-eval verify RESULT.json [RESULT2.json ...]
    python -m modo_sim.bench.verify RESULT.json

For every policy the per-start-state lists ``gt_final_coverage_per_seed`` and ``wm_final_coverage_per_seed``
must have ``summary.seeds`` entries in [0, 1], and their means must equal ``gt_final_coverage`` and
``wm_final_coverage``. From those means the tool recomputes Spearman, Pearson, Kendall tau-b, pairwise
agreement (also with the 0.02 tolerance), MMRV, the mean gap and the core metrics (trivial anchors left out);
from the per-start-state lists it recomputes the episode verdicts. It also checks ``n_policies``, the protocol
name against ``protocol_version``, and that no policy name repeats. Only fields present in the file are
compared, so older files are checked as far as they go. Bootstrap intervals (``ci95``) are random resamples
and are not recomputed.

Exit code 0 when every file is consistent, 1 when any check fails (each failure is printed on its own line).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

TOL = 1e-9
SUMMARY_METRICS = ("spearman", "pearson", "kendall_tau_b", "pairwise_agreement", "pairwise_agreement_tol0.02",
                   "mmrv", "mean_abs_gap")


def _same(a, b, tol: float = TOL) -> bool:
    """Equal numbers (NaN equals NaN, None equals NaN), equal lists, or equal other values."""
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b)
                and all(_same(x, y, tol) for x, y in zip(a, b)))
    num = (int, float, np.integer, np.floating)
    if (a is None or isinstance(a, num)) and (b is None or isinstance(b, num)) and not isinstance(a, bool):
        fa = math.nan if a is None else float(a)
        fb = math.nan if b is None else float(b)
        if math.isnan(fa) or math.isnan(fb):
            return math.isnan(fa) and math.isnan(fb)
        return abs(fa - fb) <= tol * max(1.0, abs(fa), abs(fb))
    return a == b


def _compare(errors: list[str], where: str, stored: dict, fresh: dict) -> None:
    """Compare every key of ``fresh`` that ``stored`` also has; nested dicts are compared key by key."""
    for k, v in fresh.items():
        if k not in stored:
            continue
        if isinstance(v, dict) and isinstance(stored[k], dict):
            _compare(errors, f"{where}.{k}", stored[k], v)
        elif not _same(stored[k], v):
            errors.append(f"{where}.{k} is {stored[k]!r} but the per-start-state data give {v!r}")


def verify(result: dict) -> list[str]:
    """All inconsistencies found in one result dict (empty when it is consistent)."""
    from modo_sim.bench.fidelity import PROTOCOL_VERSION, SUCCESS_COVERAGE
    from modo_sim.bench.metrics import (
        core_metrics, kendall_tau_b, mmrv, pairwise_agreement, pearson, spearman,
    )
    from modo_sim.bench.verdicts import verdicts_from_rows

    errors: list[str] = []
    if not isinstance(result, dict) or not isinstance(result.get("summary"), dict) \
            or not isinstance(result.get("policies"), list) or not result["policies"]:
        return ["not a Fidelity result: needs a 'summary' object and a non-empty 'policies' list"]
    s, rows = result["summary"], result["policies"]

    names = [r.get("policy") for r in rows]
    if None in names or len(set(names)) != len(names):
        errors.append("policy names missing or repeated")
    if "n_policies" in s and s["n_policies"] != len(rows):
        errors.append(f"summary.n_policies is {s['n_policies']} but there are {len(rows)} policies")
    proto = s.get("protocol")
    if proto is not None:
        if proto not in PROTOCOL_VERSION:
            errors.append(f"summary.protocol {proto!r} is not a known protocol ({sorted(PROTOCOL_VERSION)})")
        elif "protocol_version" in s and s["protocol_version"] != PROTOCOL_VERSION[proto]:
            errors.append(f"summary.protocol_version is {s['protocol_version']!r} but protocol {proto!r} "
                          f"is version {PROTOCOL_VERSION[proto]!r}")

    have_seeds = True
    for r in rows:
        name = r.get("policy")
        for side in ("gt", "wm"):
            key, lst = f"{side}_final_coverage", r.get(f"{side}_final_coverage_per_seed")
            if key not in r:
                errors.append(f"{name}: missing {key}")
                have_seeds = False
                continue
            if lst is None:
                have_seeds = False
                continue
            if not isinstance(lst, list) or not lst or not all(isinstance(x, (int, float)) for x in lst):
                errors.append(f"{name}: {key}_per_seed must be a non-empty list of numbers")
                have_seeds = False
                continue
            if isinstance(s.get("seeds"), int) and len(lst) != s["seeds"]:
                errors.append(f"{name}: {len(lst)} start states in {key}_per_seed but summary.seeds = {s['seeds']}")
            if not all(0.0 <= x <= 1.0 for x in lst):
                errors.append(f"{name}: a value in {key}_per_seed is outside [0, 1]")
            if not _same(r[key], float(np.mean(lst))):
                errors.append(f"{name}: {key} is {r[key]!r} but the mean of {key}_per_seed is {float(np.mean(lst))!r}")
    for r in rows:
        g, w = r.get("gt_final_coverage_per_seed"), r.get("wm_final_coverage_per_seed")
        if isinstance(g, list) and isinstance(w, list) and len(g) != len(w):
            errors.append(f"{r.get('policy')}: per-start-state lists of different length ({len(g)} vs {len(w)})")
            have_seeds = False
    if any("missing" in e for e in errors):
        return errors

    gt = [r["gt_final_coverage"] for r in rows]
    wm = [r["wm_final_coverage"] for r in rows]
    fresh = {"spearman": spearman(gt, wm), "pearson": pearson(gt, wm), "kendall_tau_b": kendall_tau_b(gt, wm),
             "pairwise_agreement": pairwise_agreement(gt, wm),
             "pairwise_agreement_tol0.02": pairwise_agreement(gt, wm, 0.02), "mmrv": mmrv(gt, wm),
             "mean_abs_gap": float(np.abs(np.asarray(gt) - np.asarray(wm)).mean()),
             "core": core_metrics(rows)}
    _compare(errors, "summary", s, fresh)
    if have_seeds and isinstance(s.get("verdicts"), dict):
        v = verdicts_from_rows(rows, "gt_final_coverage_per_seed", "wm_final_coverage_per_seed", SUCCESS_COVERAGE)
        if v is None:
            errors.append("summary.verdicts present but the per-start-state data are incomplete")
        else:
            _compare(errors, "summary.verdicts", s["verdicts"], v)
    return errors


def verify_file(path: str | Path) -> list[str]:
    """``verify`` for a JSON file; unreadable files give one error."""
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [f"cannot read {path}: {e}"]
    return verify(d)


def main(argv: list[str] | None = None) -> int:
    """Command line entry point; returns the exit code."""
    p = argparse.ArgumentParser(prog="modo-eval verify", description=__doc__.splitlines()[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="\n".join(__doc__.splitlines()[5:]))
    p.add_argument("results", nargs="+", type=Path, help="Fidelity result JSON files (from modo-eval or fidelity.py).")
    a = p.parse_args(argv)
    bad = 0
    for f in a.results:
        errs = verify_file(f)
        print(f"{'OK  ' if not errs else 'FAIL'} {f}")
        for e in errs:
            print(f"     {e}")
        bad += bool(errs)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

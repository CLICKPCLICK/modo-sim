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

Each file gets one status:

* ``OK``: consistent. A stored value rounded to fewer decimals (e.g. Spearman 0.9515) counts as equal when it
  is the fresh value rounded to that many decimals.
* ``OK`` with a note: files written before metrics v0.8.1 (no ``summary.metrics_version``) used Spearman and
  Kendall without the tie rule. For those, the structure and the per-start-state means are checked, and the
  summary metrics are reported as "not recomputed: file predates metrics v0.8.1".
* ``SKIP``: not a push-task Fidelity result (analysis files, pick-and-place results, older multi-model layouts).
* ``FAIL``: an inconsistency, one line per problem.

Result files whose ground truth is logged real episodes (``summary.ground_truth: "real"``,
``modo_sim.bench.real_results``) get the same checks plus their provenance checks (start-pose ids, video file
and tracker of every episode).

Exit code 0 unless some file has ``FAIL``.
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


def _decimals(x: float) -> int | None:
    """Number of decimals in the shortest repr of ``x``, or None for exponent notation."""
    r = repr(float(x))
    if "e" in r or "n" in r:
        return None
    return len(r.split(".")[1]) if "." in r else 0


def _same(a, b, tol: float = TOL) -> bool:
    """Equal numbers (NaN equals NaN, None equals NaN), equal lists, or equal other values.

    A stored number ``a`` with few decimals also matches ``b`` rounded to that many decimals.
    """
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b)
                and all(_same(x, y, tol) for x, y in zip(a, b)))
    num = (int, float, np.integer, np.floating)
    if (a is None or isinstance(a, num)) and (b is None or isinstance(b, num)) and not isinstance(a, bool):
        fa = math.nan if a is None else float(a)
        fb = math.nan if b is None else float(b)
        if math.isnan(fa) or math.isnan(fb):
            return math.isnan(fa) and math.isnan(fb)
        if abs(fa - fb) <= tol * max(1.0, abs(fa), abs(fb)):
            return True
        d = _decimals(fa)
        return d is not None and d < 10 and abs(round(fb, d) - fa) <= 0.5 * 10.0 ** -d + 1e-12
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


OLD_METRICS_NOTE = "summary metrics not recomputed: file predates metrics v0.8.1"


def skip_reason(result) -> str | None:
    """Why a JSON document is not a push-task Fidelity result, or None if it is one."""
    from modo_sim.bench.constants import PROTOCOL_VERSION

    if not isinstance(result, dict) or not isinstance(result.get("summary"), dict) \
            or not isinstance(result.get("policies"), list) or not result["policies"]:
        return "no 'summary' object and 'policies' list"
    rows = result["policies"]
    if not all(isinstance(r, dict) for r in rows):
        return "policies are not per-policy rows"
    if not all("gt_final_coverage" in r and "wm_final_coverage" in r for r in rows):
        return "rows have no gt_final_coverage / wm_final_coverage"
    proto = result["summary"].get("protocol")
    if proto is not None and proto not in PROTOCOL_VERSION:
        return f"protocol {proto!r} is not a push-task protocol"
    return None


def check(result) -> tuple[str, list[str]]:
    """``("OK" | "SKIP" | "FAIL", messages)`` for one result document (see the module docstring)."""
    why = skip_reason(result)
    if why is not None:
        return "SKIP", [f"not a push-task Fidelity result ({why})"]
    errors = verify(result)
    from modo_sim.bench import real_results

    if real_results.is_real(result):   # ground truth from logged real episodes: also check their provenance
        errors += real_results.validate(result)
    if errors:
        return "FAIL", errors
    if "metrics_version" in result["summary"]:
        return "OK", []
    # Before metrics v0.8.1: the summary metrics are compared but a mismatch is only a note.
    old = verify(result, recompute_old=True)
    return "OK", ([] if not old else [f"{OLD_METRICS_NOTE} ({len(old)} value(s) differ under the current definitions)"])


def verify(result: dict, recompute_old: bool = False) -> list[str]:
    """All inconsistencies found in one result dict (empty when it is consistent).

    Files without ``summary.metrics_version`` (before metrics v0.8.1) get only the structural and
    per-start-state checks; their summary metrics used older definitions and are not compared, unless
    ``recompute_old`` is set (then only the summary-metric mismatches are returned).
    """
    from modo_sim.bench.constants import PROTOCOL_VERSION
    from modo_sim.bench.metrics import SUCCESS_COVERAGE, success_coverage  # noqa: F401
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

    if "metrics_version" not in s and not recompute_old:
        return errors
    if recompute_old:
        errors = []
    gt = [r["gt_final_coverage"] for r in rows]
    wm = [r["wm_final_coverage"] for r in rows]
    fresh = {"spearman": spearman(gt, wm), "pearson": pearson(gt, wm), "kendall_tau_b": kendall_tau_b(gt, wm),
             "pairwise_agreement": pairwise_agreement(gt, wm),
             "pairwise_agreement_tol0.02": pairwise_agreement(gt, wm, 0.02), "mmrv": mmrv(gt, wm),
             "mean_abs_gap": float(np.abs(np.asarray(gt) - np.asarray(wm)).mean()),
             "core": core_metrics(rows)}
    _compare(errors, "summary", s, fresh)
    if have_seeds and isinstance(s.get("verdicts"), dict):
        v = verdicts_from_rows(rows, "gt_final_coverage_per_seed", "wm_final_coverage_per_seed",
                               success_coverage(s.get("env_id")))
        if v is None:
            errors.append("summary.verdicts present but the per-start-state data are incomplete")
        else:
            _compare(errors, "summary.verdicts", s["verdicts"], v)
    return errors


def check_file(path: str | Path) -> tuple[str, list[str]]:
    """``check`` for a JSON file; an unreadable file is a FAIL."""
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return "FAIL", [f"cannot read {path}: {e}"]
    return check(d)


def verify_file(path: str | Path) -> list[str]:
    """Problems found in a JSON file (empty for OK and SKIP)."""
    status, msgs = check_file(path)
    return msgs if status == "FAIL" else []


def main(argv: list[str] | None = None) -> int:
    """Command line entry point; returns the exit code."""
    p = argparse.ArgumentParser(prog="modo-eval verify", description=__doc__.splitlines()[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="\n".join(__doc__.splitlines()[5:]))
    p.add_argument("results", nargs="+", type=Path, help="Fidelity result JSON files (from modo-eval or fidelity.py).")
    a = p.parse_args(argv)
    bad = 0
    for f in a.results:
        status, msgs = check_file(f)
        if status == "SKIP":
            print(f"SKIP {f}: {msgs[0]}")
            continue
        print(f"{status:4s} {f}")
        for m in msgs:
            print(f"     {m}")
        bad += status == "FAIL"
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

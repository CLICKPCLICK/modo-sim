# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Compare Fidelity result files of the same run made on different platforms (Linux, macOS, Windows).

    python scripts/compare_platform_summaries.py linux.json macos.json windows.json

MuJoCo results differ in the last digits between platforms, and after many contact steps such a difference
can flip an episode. This script checks whether that reaches the benchmark's conclusions. Every file must
score the same policies on the same start states. The first file is the reference. The check fails when:

* two policies more than ``--tol`` apart in one file (default 0.02 final coverage, the leaderboard's
  pairwise-agreement tolerance) are in the opposite order in another file, for physics (``gt``) or for the
  world model (``wm``);
* Spearman or MMRV differs from the reference by more than ``--metric-tol`` (default 0.05).

Per-policy coverage differences and the episode verdict counts are printed for information only. Exit code 0
when the files agree, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

VERDICT_COUNTS = ("both_pass", "both_fail", "false_pass", "false_fail")


def order_flips(ref: dict[str, float], other: dict[str, float], tol: float) -> list[tuple[str, str]]:
    """Pairs (a, b) with a better than b by more than ``tol`` in one file and worse by more than ``tol`` in the
    other. A pair only counts when it is clearly ordered in both files, so near-ties never fail the check."""
    names = sorted(ref)
    return [(a, b) for a in names for b in names
            if ref[a] - ref[b] > tol and other[b] - other[a] > tol]


def _num(v) -> float:
    return math.nan if v is None else float(v)


def compare(results: list[dict], labels: list[str], tol: float = 0.02, metric_tol: float = 0.05) -> tuple[list[str], list[str]]:
    """``(problems, report_lines)`` for result dicts of the same run on different platforms."""
    problems, lines = [], []
    rows = [{r["policy"]: r for r in d["policies"]} for d in results]
    ref_names = set(rows[0])
    for lab, rw, d in zip(labels[1:], rows[1:], results[1:]):
        if set(rw) != ref_names:
            problems.append(f"{lab}: policies differ from {labels[0]} ({sorted(set(rw) ^ ref_names)})")
        if d["summary"].get("seeds") != results[0]["summary"].get("seeds") or \
                d["summary"].get("first_seed") != results[0]["summary"].get("first_seed"):
            problems.append(f"{lab}: start states differ from {labels[0]}")
    if problems:
        return problems, lines
    names = sorted(ref_names)
    for side in ("gt", "wm"):
        key = f"{side}_final_coverage"
        ref = {n: rows[0][n][key] for n in names}
        for lab, rw in zip(labels[1:], rows[1:]):
            other = {n: rw[n][key] for n in names}
            flips = order_flips(ref, other, tol) + [(b, a) for a, b in order_flips(other, ref, tol)]
            for a, b in sorted(set(flips)):
                problems.append(f"{lab}: {side} order of {a} and {b} is the opposite of {labels[0]} "
                                f"({ref[a]:.3f} vs {ref[b]:.3f} there, {other[a]:.3f} vs {other[b]:.3f} here)")
            worst = max(names, key=lambda n: abs(other[n] - ref[n]))
            lines.append(f"{lab:10s} {side} largest coverage difference from {labels[0]}: "
                         f"{abs(other[worst] - ref[worst]):.4f} ({worst})")
    for metric in ("spearman", "mmrv"):
        r0 = _num(results[0]["summary"].get(metric))
        for lab, d in zip(labels[1:], results[1:]):
            v = _num(d["summary"].get(metric))
            if math.isnan(r0) != math.isnan(v) or (not math.isnan(r0) and abs(v - r0) > metric_tol):
                problems.append(f"{lab}: {metric} {v:.4f} differs from {labels[0]}'s {r0:.4f} by more than {metric_tol}")
    lines.append(f"{'platform':10s} {'spearman':>9s} {'mmrv':>7s}  " + " ".join(f"{k:>10s}" for k in VERDICT_COUNTS))
    for lab, d in zip(labels, results):
        s, v = d["summary"], d["summary"].get("verdicts") or {}
        lines.append(f"{lab:10s} {_num(s.get('spearman')):9.4f} {_num(s.get('mmrv')):7.4f}  "
                     + " ".join(f"{v.get(k, '-')!s:>10s}" for k in VERDICT_COUNTS))
    return problems, lines


def main(argv: list[str] | None = None) -> int:
    """Command line entry point; returns the exit code."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="\n".join(__doc__.splitlines()[2:]))
    p.add_argument("results", nargs="+", type=Path, help="Result JSON files; the first is the reference.")
    p.add_argument("--labels", nargs="*", default=None, help="A name per file (default: the file names).")
    p.add_argument("--tol", type=float, default=0.02)
    p.add_argument("--metric-tol", type=float, default=0.05)
    a = p.parse_args(argv)
    if len(a.results) < 2:
        p.error("need at least two result files")
    labels = a.labels or [f.stem for f in a.results]
    if len(labels) != len(a.results):
        p.error("one label per file")
    results = [json.loads(f.read_text(encoding="utf-8")) for f in a.results]
    problems, lines = compare(results, labels, a.tol, a.metric_tol)
    print("\n".join(lines))
    for m in problems:
        print("MISMATCH", m)
    print("AGREE" if not problems else f"DISAGREE ({len(problems)} problems)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

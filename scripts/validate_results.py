# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Check every result file under research/results before it is relied on.

    python scripts/validate_results.py        # exit 1 and list the problems if any file fails

- Every ``*.json`` parses and is listed in ``registry.json`` (and every registry path exists).
- Fidelity files (``policies`` + ``summary``): unique policy names; each policy has one known pair of true
  and imagined scores (final coverage, success, progress or coverage) in [0, 1]; per-start-state lists, where
  stored, have equal lengths that match ``summary.seeds``; rank correlations lie in [-1, 1] or are null;
  optional ``summary.platform``, when present, is a JSON object with valid string/null metadata fields and a
  positive integer/null ``cpu_count``.
- Failure-boundary files (``boundary``): every scan has as many true and imagined rates as values, in [0, 1].
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "research" / "results"
PAIRS = [("gt_final_coverage", "wm_final_coverage"), ("gt_success", "wm_success"), ("gt_progress", "wm_progress"),
         ("gt_coverage", "wm_coverage")]
CORR = ("spearman", "kendall_tau", "kendall", "pearson")
PLATFORM_STR_FIELDS = (
    "python", "numpy", "torch", "mujoco", "gymnasium",
    "os", "system", "release", "machine", "processor", "cpu_model", "torch_cpu_capability",
)


def _unit(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and -1e-9 <= x <= 1 + 1e-9


def check_platform(p: object) -> list[str]:
    if not isinstance(p, dict):
        return ["summary.platform must be a JSON object"]
    errs = []
    for k in PLATFORM_STR_FIELDS:
        v = p.get(k)
        if v is not None and not isinstance(v, str):
            errs.append(f"summary.platform.{k} must be a string or null")
    if "cpu_count" in p and p["cpu_count"] is not None:
        c = p["cpu_count"]
        if isinstance(c, bool) or not isinstance(c, int) or c <= 0:
            errs.append(f"summary.platform.cpu_count = {c!r} must be a positive integer or null")
    return errs


def check_fidelity(d: dict) -> list[str]:
    errs = []
    pol, s = d["policies"], d["summary"]
    names = [p.get("policy") for p in pol]
    if len(names) != len(set(names)) or None in names:
        errs.append("policy names missing or repeated")
    for p in pol:
        pair = next(((g, w) for g, w in PAIRS if g in p and w in p), None)
        if pair is None:
            errs.append(f"{p.get('policy')}: no known pair of true and imagined scores")
            continue
        if not (_unit(p[pair[0]]) and _unit(p[pair[1]])):
            errs.append(f"{p.get('policy')}: {pair[0]}/{pair[1]} outside [0, 1]")
        g, w = p.get(pair[0] + "_per_seed"), p.get(pair[1] + "_per_seed")
        if g is not None or w is not None:
            if g is None or w is None or len(g) != len(w):
                errs.append(f"{p.get('policy')}: per-start-state lists missing or of different length")
            elif not all(_unit(x) for x in g + w):
                errs.append(f"{p.get('policy')}: per-start-state score outside [0, 1]")
            elif isinstance(s.get("seeds"), int) and len(g) != s["seeds"]:
                errs.append(f"{p.get('policy')}: {len(g)} start states but summary.seeds = {s['seeds']}")
    for k in CORR:
        v = s.get(k)
        if v is not None and not (isinstance(v, (int, float)) and (math.isnan(v) or -1 - 1e-9 <= v <= 1 + 1e-9)):
            errs.append(f"summary.{k} = {v} outside [-1, 1]")
    if "platform" in s:
        errs += check_platform(s["platform"])
    return errs


def check_boundary(d: dict) -> list[str]:
    errs = []
    for factor, b in d["boundary"].items():
        for pol, v in b.get("per_policy", {}).items():
            n = len(v.get("values", []))
            if len(v.get("gt_success", [])) != n or len(v.get("wm_success", [])) != n:
                errs.append(f"{factor}/{pol}: rates and values differ in length")
            elif not all(_unit(x) for x in v["gt_success"] + v["wm_success"]):
                errs.append(f"{factor}/{pol}: success rate outside [0, 1]")
    return errs


def validate(root: Path = RESULTS) -> list[str]:
    problems = []
    reg = json.loads((root / "registry.json").read_text(encoding="utf-8"))
    listed = {e["path"] for e in reg["files"]}
    files = sorted(p for p in root.rglob("*.json") if p.name != "registry.json")
    for f in files:
        rel = f.relative_to(root).as_posix()
        if ".partial." in f.name:
            continue
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            problems.append(f"{rel}: does not parse ({e})")
            continue
        if rel not in listed:
            problems.append(f"{rel}: not in registry.json (run scripts/build_results_registry.py)")
        if isinstance(d, dict) and "policies" in d and "summary" in d:
            problems += [f"{rel}: {e}" for e in check_fidelity(d)]
        elif isinstance(d, dict) and "boundary" in d:
            problems += [f"{rel}: {e}" for e in check_boundary(d)]
    for path in sorted(listed):
        if not (root / path).exists():
            problems.append(f"registry.json lists a missing file: {path}")
    return problems


def main() -> int:
    problems = validate()
    for p in problems:
        print(p)
    n = sum(1 for p in RESULTS.rglob("*.json") if p.name != "registry.json")
    print(f"{n} result files checked, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

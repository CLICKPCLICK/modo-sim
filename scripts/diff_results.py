# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Show summary metrics and per-policy score differences between two Fidelity result files."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

from modo_sim.results import ResultFormatError
from modo_sim.results import load_result as load_typed_result

METRICS = (
    "spearman", "pearson", "mean_abs_gap", "mmrv", "kendall_tau_b",
    "pairwise_agreement", "pairwise_agreement_tol0.02",
)


def _load_minimal(path: str | Path) -> dict[str, Any]:
    """Read and minimally validate a result file that ``modo_sim.results`` does not read: pick-place results and
    older files without final coverages (the checks this script always made)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("summary"), dict):
        raise ValueError(f"{path}: expected an object with a summary object")
    rows = data.get("policies")
    if not isinstance(rows, list):
        raise ValueError(f"{path}: expected a policies list")
    names = [row.get("policy") for row in rows if isinstance(row, dict)]
    if len(names) != len(rows) or any(not isinstance(name, str) or not name for name in names):
        raise ValueError(f"{path}: every policy row needs a non-empty policy name")
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: policy names must be unique")
    return data


def load_result(path: str | Path) -> dict[str, Any]:
    """Read and validate a Fidelity result file with ``modo_sim.results``; a file it does not read (a pick-place
    result, or an older file) falls back to the minimal checks, so every result this script compared before still
    compares (a ``ValueError`` if it is not a result file at all)."""
    try:
        return dict(load_typed_result(path).raw)
    except ResultFormatError:
        return _load_minimal(path)


def _per_seed(row: dict[str, Any], key: str) -> list[float] | None:
    values = row.get(f"{key}_per_seed")
    if values is None:
        return None
    if not isinstance(values, list) or not values:
        raise ValueError(f"policy {row['policy']}: {key}_per_seed must be a non-empty list")
    try:
        scores = [float(value) for value in values]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"policy {row['policy']}: {key}_per_seed must contain numbers") from exc
    if not all(math.isfinite(score) for score in scores):
        raise ValueError(f"policy {row['policy']}: {key}_per_seed contains a non-finite score")
    return scores


def _mean_score(row: dict[str, Any], key: str) -> float | None:
    values = _per_seed(row, key)
    if values is not None:
        return statistics.fmean(values)
    value = row.get(key)
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def _format(value: float | None) -> str:
    return "—" if value is None else f"{value:.4f}"


def compare(a: dict[str, Any], b: dict[str, Any]) -> str:
    """Format a side-by-side comparison and warnings for non-matching pools or start states."""
    rows_a = {row["policy"]: row for row in a["policies"]}
    rows_b = {row["policy"]: row for row in b["policies"]}
    only_a, only_b = sorted(rows_a.keys() - rows_b.keys()), sorted(rows_b.keys() - rows_a.keys())
    warnings = []
    if only_a or only_b:
        details = []
        if only_a:
            details.append("only in A: " + ", ".join(only_a))
        if only_b:
            details.append("only in B: " + ", ".join(only_b))
        warnings.append("policy pools differ (" + "; ".join(details) + ")")

    for name in sorted(rows_a.keys() & rows_b.keys()):
        true_a = _per_seed(rows_a[name], "gt_final_coverage")
        true_b = _per_seed(rows_b[name], "gt_final_coverage")
        if true_a is None or true_b is None:
            if true_a != true_b:
                warnings.append(f"{name}: start states cannot be compared because one file lacks per-start-state true scores")
        elif len(true_a) != len(true_b):
            warnings.append(f"{name}: start-state counts differ ({len(true_a)} in A, {len(true_b)} in B)")
        elif any(not math.isclose(x, y, rel_tol=0.0, abs_tol=1e-9) for x, y in zip(true_a, true_b)):
            warnings.append(f"{name}: true per-start-state scores differ; start states or physics may differ")

    sa, sb = a["summary"], b["summary"]
    for key in ("env_id", "protocol", "horizon", "mujoco_version"):
        if key in sa and key in sb and sa[key] != sb[key]:
            warnings.append(f"run settings differ: {key} is {sa[key]!r} in A and {sb[key]!r} in B")

    lines = ["Summary metrics", "metric                                      A         B       A − B"]
    for prefix, left_summary, right_summary in (
        ("", sa, sb), ("core.", sa.get("core", {}), sb.get("core", {})),
    ):
        if not isinstance(left_summary, dict) or not isinstance(right_summary, dict):
            continue
        for key in METRICS:
            va, vb = left_summary.get(key), right_summary.get(key)
            if not any(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (va, vb)):
                continue
            left = float(va) if isinstance(va, (int, float)) else None
            right = float(vb) if isinstance(vb, (int, float)) else None
            delta = None if left is None or right is None else left - right
            lines.append(f"{prefix + key:40s} {_format(left):>8s} {_format(right):>8s} {_format(delta):>10s}")
    core_a = sa.get("core", {})
    core_b = sb.get("core", {})
    pee_a = core_a.get("physics_episode_equivalent", {}) if isinstance(core_a, dict) else {}
    pee_b = core_b.get("physics_episode_equivalent", {}) if isinstance(core_b, dict) else {}
    if isinstance(pee_a, dict) and isinstance(pee_b, dict):
        for key in ("pee", "pee_lower_bound"):
            va, vb = pee_a.get(key), pee_b.get(key)
            if isinstance(va, (int, float)) or isinstance(vb, (int, float)):
                left = float(va) if isinstance(va, (int, float)) else None
                right = float(vb) if isinstance(vb, (int, float)) else None
                delta = None if left is None or right is None else left - right
                lines.append(f"{('core.physics_episode_equivalent.' + key):40s} "
                             f"{_format(left):>8s} {_format(right):>8s} {_format(delta):>10s}")

    lines.extend(("", "Per-policy mean coverage", "policy                         A GT      B GT    Δ GT     A WM      B WM    Δ WM"))
    for name in sorted(rows_a.keys() | rows_b.keys()):
        ra, rb = rows_a.get(name, {}), rows_b.get(name, {})
        ag, bg = _mean_score(ra, "gt_final_coverage"), _mean_score(rb, "gt_final_coverage")
        aw, bw = _mean_score(ra, "wm_final_coverage"), _mean_score(rb, "wm_final_coverage")
        dg = None if ag is None or bg is None else ag - bg
        dw = None if aw is None or bw is None else aw - bw
        lines.append(f"{name:29s} {_format(ag):>8s} {_format(bg):>8s} {_format(dg):>8s} "
                     f"{_format(aw):>8s} {_format(bw):>8s} {_format(dw):>8s}")
    if warnings:
        lines.extend(("", "Warnings", *(f"- {warning}" for warning in warnings)))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("a", type=Path, help="first Fidelity result JSON")
    parser.add_argument("b", type=Path, help="second Fidelity result JSON")
    args = parser.parse_args(argv)
    try:
        print(compare(load_result(args.a), load_result(args.b)))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

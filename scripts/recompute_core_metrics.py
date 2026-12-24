# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Recompute ranking metrics with and without the trivial anchor policies for every stored result file.

Reads each JSON in research/results/ that has per-policy true and imagined scores and writes
research/results/analysis/core_metrics_all.json: for every file, Spearman, Kendall tau-b, MMRV and pairwise
agreement on all policies and on the core pool (without ``random`` and ``hold``). No rollouts are run; the
stored result files are only read.

Usage:
    python scripts/recompute_core_metrics.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from modo_sim.bench.metrics import TRIVIAL_POLICIES, core_metrics

ROOT = Path(__file__).resolve().parents[1] / "research" / "results"
OUT = ROOT / "analysis" / "core_metrics_all.json"


def _rows(d: dict) -> list[dict] | None:
    pol = d.get("policies") if isinstance(d, dict) else None
    if not isinstance(pol, list) or not pol:
        return None
    if not all(isinstance(r, dict) and {"policy", "gt_final_coverage", "wm_final_coverage"} <= set(r) for r in pol):
        return None
    return pol


def _clean(x):
    return None if isinstance(x, float) and math.isnan(x) else x


def main() -> None:
    files = {}
    for path in sorted(ROOT.rglob("*.json")):
        rel = path.relative_to(ROOT).as_posix()
        if rel.startswith("analysis/") or rel == "registry.json":
            continue
        try:
            d = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        rows = _rows(d)
        if rows is None:
            continue
        s = d.get("summary", {}) if isinstance(d.get("summary"), dict) else {}
        full = core_metrics(rows, exclude=())
        core = core_metrics(rows)
        files[rel] = {
            "protocol": s.get("protocol"),
            "seeds": s.get("seeds"),
            "n_policies": full["n_policies"],
            "all": {k: _clean(full[k]) for k in ("spearman", "kendall_tau_b", "mmrv", "pairwise_agreement")},
            "core": {k: _clean(core[k]) for k in ("spearman", "kendall_tau_b", "mmrv", "pairwise_agreement")},
            "core_n_policies": core["n_policies"],
            "anchors_present": core["excluded"],
        }
    drops = [v["all"]["spearman"] - v["core"]["spearman"] for v in files.values()
             if v["anchors_present"] and v["all"]["spearman"] is not None and v["core"]["spearman"] is not None]
    drops.sort()
    out = {
        "description": "Ranking metrics on all policies and on the core pool (without the trivial anchors "
                       f"{list(TRIVIAL_POLICIES)}), recomputed from stored per-policy scores; no rollouts.",
        "n_files": len(files),
        "n_files_with_anchors": len(drops),
        "median_spearman_drop_without_anchors": drops[len(drops) // 2] if drops else None,
        "files": files,
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"{len(files)} files -> {OUT.relative_to(ROOT.parents[1])}; "
          f"median Spearman drop without anchors {out['median_spearman_drop_without_anchors']}")


if __name__ == "__main__":
    main()

# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Ranking fidelity in SIMPLER units from any set of Fidelity result files (issue #414).

Real-vs-sim evaluation papers (SIMPLER, Li et al. 2024) report Pearson correlation and MMRV of per-policy success
rates. This computes those, with Spearman, Kendall tau-b and the success-rate mean absolute error, for every given
result (``modo_sim.bench.metrics.simpler_metrics``: physics against the world model, every metric on success rates
at the task's threshold) and prints one table:

    python benchmarks/simpler_table.py research/results/push_t/*.json --out simpler_table.json
    python benchmarks/simpler_table.py RESULT.json --exclude-trivial      # leave out random and hold

Files that are not Fidelity results with per-start-state coverages are listed as skipped.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modo_sim.bench.metrics import TRIVIAL_POLICIES, simpler_metrics  # noqa: E402
from modo_sim.bench.resume import write_json  # noqa: E402

COLUMNS = ("spearman", "kendall_tau_b", "pearson", "mmrv", "success_rate_mae")


def row(path: Path, exclude_trivial: bool = False) -> dict[str, Any]:
    """One table row for a result file, or ``{"file", "skipped": reason}``."""
    try:
        doc = json.loads(path.read_text())
        s, rows = doc["summary"], doc["policies"]
        m = simpler_metrics(rows, s.get("env_id"), TRIVIAL_POLICIES if exclude_trivial else ())
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as e:
        return {"file": str(path), "skipped": f"{type(e).__name__}: {e}"}
    return {"file": str(path), "world_model": s.get("world_model"), "env_id": s.get("env_id", "ModoPushT-v0"),
            "seeds": s.get("seeds"), "policies": len(m["policies"]), **{k: m[k] for k in COLUMNS}}


def table(rows: list[dict[str, Any]]) -> str:
    def f(x):
        return "-" if x is None or x != x else f"{x:.3f}"
    out = ["| result | world model | env | policies | Spearman | Kendall tau-b | Pearson | MMRV | success MAE |",
           "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        if "skipped" in r:
            continue
        out.append(f"| {Path(r['file']).name} | {r['world_model']} | {r['env_id']} | {r['policies']} | "
                   + " | ".join(f(r[k]) for k in COLUMNS) + " |")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("results", nargs="+", type=Path)
    p.add_argument("--exclude-trivial", action="store_true", help="leave out " + " and ".join(TRIVIAL_POLICIES))
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)
    rows = [row(f, a.exclude_trivial) for f in a.results]
    print(table(rows))
    skipped = [r for r in rows if "skipped" in r]
    for r in skipped:
        print(f"skipped {r['file']}: {r['skipped']}", file=sys.stderr)
    if a.out is not None:
        write_json(a.out, {"kind": "simpler_table", "basis": "success rate", "rows": rows}, indent=2, newline=True)
    return 0 if len(skipped) < len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())

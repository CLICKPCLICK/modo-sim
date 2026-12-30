# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Occlusion track (issue #467): fidelity of a pixel world model per level of arm occlusion. [EXPERIMENTAL]

The run is the Fidelity Benchmark with ``--view arm``: the world model's context frames show the SO-ARM100 holding
the pusher, drawn with ``modo_sim.bench.arm_view``; physics, policies and ground truth are Push-T's.

    python -m modo_sim.bench.fidelity --world-model frames:package.module:Class --view arm \\
        --expert-eps 0 0.1 0.2 0.3 0.5 --cem-eps 0 0.3 --chase-eps 0 0.3 --seeds 30 --out arm_view.json --resume
    python benchmarks/occlusion_track.py arm_view.json          # the per-level table, as Markdown

The table comes from ``summary.occlusion_levels`` of the result file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _fmt(x: float | None, pct: bool = False) -> str:
    if x is None:
        return "-"
    return f"{100 * x:.1f}%" if pct else f"{x:.3f}"


def table(result: dict) -> str:
    """Markdown table of ``summary.occlusion_levels``: one row per level."""
    s = result["summary"]
    if s.get("view") != "arm" or "occlusion_levels" not in s:
        raise ValueError("not an occlusion-track result: run the benchmark with --view arm")
    lines = ["| occlusion | episodes | mean occlusion | mean abs coverage gap | success agreement |",
             "|---|---:|---:|---:|---:|"]
    for lv in s["occlusion_levels"]:
        lo, hi = lv["level"]
        lines.append(f"| {100 * lo:.0f}-{100 * hi:.0f}% | {lv['episodes']} | {_fmt(lv['mean_occlusion'], True)} | "
                     f"{_fmt(lv['mean_abs_coverage_gap'])} | {_fmt(lv['success_agreement'], True)} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("result", type=Path, help="a result file written with --view arm")
    args = ap.parse_args(argv)
    result = json.loads(args.result.read_text())
    print(f"{result['summary']['world_model']}, {result['summary']['seeds']} start states")
    print(table(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

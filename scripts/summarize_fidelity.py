# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Summarize Fidelity Benchmark results over several world-model training seeds.

    python scripts/summarize_fidelity.py --group "Random data" runs/fid01_rand_s*.json \
        --group "Random + 20% expert" runs/fid01_mix_s*.json \
        --ref Oracle runs/fid01_oracle.json --ref Frozen runs/fid01_frozen.json --out research/results/fidelity_v01_summary.json

Prints a table (mean +- standard deviation over files in a group) as Markdown, or as CSV or plain text with --format.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

METRICS = [
    ("spearman", "Spearman", 2),
    ("pearson", "Pearson", 2),
    ("mean_abs_gap", "Mean absolute coverage gap", 3),
    ("mmrv", "MMRV (lower is better)", 3),
    ("dp_replay_50", "Diffusion Policy replay error, 50 steps (cm)", 1),
    ("dp_replay_100", "Diffusion Policy replay error, 100 steps (cm)", 1),
]


def load(path: Path) -> dict:
    d = json.loads(path.read_text())
    s = dict(d["summary"])
    dp = [p["replay_t_err_cm@10/50/100"] for p in d["policies"] if p["policy"].startswith("dp")]
    s["dp_replay_50"], s["dp_replay_100"] = (float(x) for x in np.mean(dp, 0)[1:])
    return s


def print_table(rows: list[list[str]], fmt: str) -> None:
    """Print rows of cells; the first row is the header."""
    if fmt == "csv":
        csv.writer(sys.stdout, lineterminator="\n").writerows(rows)
    elif fmt == "text":
        widths = [max(map(len, col)) for col in zip(*rows)]
        for row in rows:
            print("  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip())
    else:
        header, *body = ["| " + " | ".join(row) + " |" for row in rows]
        print("\n".join([header, "| --- |" + " --- |" * (len(rows[0]) - 1), *body]))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--group", nargs="+", action="append", default=[], metavar=("NAME", "FILE"))
    p.add_argument("--ref", nargs=2, action="append", default=[], metavar=("NAME", "FILE"))
    p.add_argument("--out", type=Path)
    p.add_argument("--format", choices=("md", "csv", "text"), default="md", help="format of the printed table")
    args = p.parse_args()
    cols = [(g[0], [load(Path(f)) for f in g[1:]]) for g in args.group] + [(r[0], [load(Path(r[1]))]) for r in args.ref]
    out = {}
    rows = [["Metric", *(f"{n} (n={len(rs)})" if len(rs) > 1 else n for n, rs in cols)]]
    for key, label, dec in METRICS:
        cells = []
        for name, rs in cols:
            v = np.array([r[key] for r in rs], float)
            out.setdefault(name, {})[key] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                                              "values": v.tolist()}
            cells.append(f"{v.mean():.{dec}f} ± {v.std(ddof=1):.{dec}f}" if len(v) > 1 else f"{v.mean():.{dec}f}")
        rows.append([label, *cells])
    print_table(rows, args.format)
    if args.out:
        args.out.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Write the per-family table of ``benchmarks/LEADERBOARD.md`` from the mixed-large result files.

For each world model on the 20-policy ``mixed-large`` track (four policy families) the table gives, per family,
the mean imagined-minus-true final coverage (the family's bias) and the Spearman over all non-reference
policies when that family is left out, with a 95% start-state bootstrap interval
(``benchmarks/family_holdout.py``). Everything is recomputed from the per-start-state scores in the result
files, so the table cannot drift from them.

The table sits between ``<!-- families:mixed-large -->`` and ``<!-- /families -->``.

    python scripts/make_family_table.py           # rewrite the table in place
    python scripts/make_family_table.py --check   # exit 1 if the committed table differs
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

from family_holdout import analyse, family, load  # noqa: E402

PAGE = ROOT / "benchmarks" / "LEADERBOARD.md"
PUSH_T = ROOT / "research" / "results" / "push_t"
ROWS = (  # (label, result file, run)
    ("Physics oracle, finite-difference velocities", "fidelity_oracle_mixed_large_30seeds_p10_kaggle_run89h.json", "89h"),
    ("World Model v0, large dynamics, random + 20% expert data (seed 0)",
     "fidelity_wm_big_mix20_s0_mixed_large_30seeds_p10_kaggle_run89j.json", "89j"),
    ("World Model v0 from the Fidelity Kit (small dynamics, random data)",
     "fidelity_wm_kit_mixed_large_30seeds_p10_kaggle_run89i.json", "89i"),
)
FAMILIES = (("diffusion", "Diffusion Policy"), ("planner", "planner"), ("scheduled", "scheduled-noise planner"),
            ("mpc", "shooting MPC"))
BLOCK = re.compile(r"(<!-- families:mixed-large -->\n)(?P<body>.*?)(<!-- /families -->)", re.S)


def _ci(x: dict) -> str:
    lo = "–" if x["lo"] is None else f"{x['lo']:.2f}"
    hi = "–" if x["hi"] is None else f"{x['hi']:.2f}"
    return f"{x['value']:.2f} [{lo}, {hi}]"


def render() -> str:
    head = ("| World model (run) | Spearman, 18 policies | " + " | ".join(f"{n}: bias / without it" for _, n in FAMILIES)
            + " |\n| --- | --- | " + " | ".join("---" for _ in FAMILIES) + " |\n")
    lines = []
    for label, fname, run in ROWS:
        names, G, W = load(PUSH_T / fname)
        res = analyse(names, G, W, resamples=2000, seed=0)
        cells = []
        for key, _ in FAMILIES:
            rows = [i for i, n in enumerate(names) if family(n) == key]
            bias = float((W[rows].mean(1) - G[rows].mean(1)).mean())
            cells.append(f"{bias:+.3f} / {_ci(res['leave_one_out'][key])}")
        lines.append(f"| {label} ({run}) | {_ci(res['pool'])} | " + " | ".join(cells) + " |")
    return head + "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="Exit 1 if the committed table differs; write nothing.")
    args = ap.parse_args(argv)
    page = PAGE.read_text(encoding="utf-8")
    m = BLOCK.search(page)
    if not m:
        print("no <!-- families:mixed-large --> block in", PAGE)
        return 1
    new = render()
    if args.check:
        if m["body"] != new:
            print("family table out of date - run python scripts/make_family_table.py")
            return 1
        print("family table matches the result files")
        return 0
    PAGE.write_text(page[: m.start("body")] + new + page[m.end("body"):], encoding="utf-8")
    print("wrote the family table" + ("" if m["body"] == new else " (changed)"))
    return 0


if __name__ == "__main__":
    np.seterr(all="ignore")
    raise SystemExit(main())

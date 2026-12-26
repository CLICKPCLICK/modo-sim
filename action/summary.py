# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Write a GitHub job summary and step outputs from a modo-eval result JSON (used by action.yml).

    python summary.py RESULT.json

Appends a Markdown table to $GITHUB_STEP_SUMMARY and ``spearman=`` / ``mmrv=`` lines to $GITHUB_OUTPUT when those
variables are set; always prints the table. Only the standard library is used.
"""

from __future__ import annotations

import json
import math
import os
import sys


def _fmt(x, digits: int = 3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:.{digits}f}" if isinstance(x, (int, float)) else str(x)


def table(result: dict) -> str:
    """The Markdown summary of one result."""
    s = result["summary"]
    core = s.get("core") or {}
    v = s.get("verdicts") or {}
    pee = core.get("physics_episode_equivalent") or {}
    if pee.get("pee") is not None:
        pee_txt = f"about {pee['pee']}"
    elif pee.get("pee_lower_bound") is not None:
        pee_txt = f"more than {pee['pee_lower_bound']}"
    else:
        pee_txt = "n/a"
    rows = [
        ("World model", s.get("world_model")),
        ("Task / track", f"{s.get('env_id')} / {s.get('track', '?')}"),
        ("Policies x start states", f"{s.get('n_policies')} x {s.get('seeds')}"),
        ("Spearman (all policies)", _fmt(s.get("spearman"))),
        ("MMRV (all policies)", _fmt(s.get("mmrv"))),
        ("Spearman (core, without random and hold)", _fmt(core.get("spearman"))),
        ("Episode verdict kappa", _fmt(v.get("kappa"), 2)),
        ("Physics-episode equivalent (core)", pee_txt),
        ("modo-sim / MuJoCo", f"{s.get('modo_version')} / {s.get('mujoco_version')}"),
    ]
    lines = ["### Modo Fidelity Benchmark", "", "| | |", "| --- | --- |"]
    lines += [f"| {k} | {val} |" for k, val in rows]
    lines += ["", "The quick track is a smoke test, not a leaderboard track. See "
              "https://clickpclick.github.io/modo-website/benchmark/ for the tracks."]
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    with open(argv[0], encoding="utf-8") as f:
        result = json.load(f)
    text = table(result)
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(text)
    if os.environ.get("GITHUB_OUTPUT"):
        s = result["summary"]
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write(f"spearman={_fmt(s.get('spearman'), 4)}\nmmrv={_fmt(s.get('mmrv'), 4)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

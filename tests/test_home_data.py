# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The numbers the website home page shows come from stored result files, unchanged.

docs/assets/data/home_policies.json and home_verdicts.json are written by
modo-website/website/tools/export_home_data.py from one result file; this test recomputes them from that
file, so a hand edit or a stale export fails CI.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "assets" / "data"


def _load(name):
    p = DATA / name
    if not p.exists():
        pytest.skip(f"{name} not exported")
    return json.loads(p.read_text())


def _result(source: str) -> dict:
    path = ROOT / source.split(":", 1)[0]
    assert path.exists(), f"source file missing: {path}"
    return json.loads(path.read_text())


def test_policies_match_result_file():
    home = _load("home_policies.json")
    res = _result(home["source"])
    rows = {r["policy"]: r for r in res["policies"]}
    assert len(home["policies"]) == len(rows)
    assert home["spearman"] == round(res["summary"]["spearman"], 3)
    assert home["mmrv"] == round(res["summary"]["mmrv"], 4)
    for p in home["policies"]:
        r = rows[p["name"]]
        assert p["true"] == round(r["gt_final_coverage"], 3)
        assert p["dream"] == round(r["wm_final_coverage"], 3)
    # swapped pairs: exactly the pairs whose order differs between physics and the world model
    names = list(rows)
    swaps = {tuple(sorted((a, b))) for i, a in enumerate(names) for b in names[i + 1:]
             if (rows[a]["gt_final_coverage"] - rows[b]["gt_final_coverage"])
             * (rows[a]["wm_final_coverage"] - rows[b]["wm_final_coverage"]) < 0}
    assert {tuple(sorted(s)) for s in home["swapped_pairs"]} == swaps


def test_verdicts_match_result_file():
    home = _load("home_verdicts.json")
    res = _result(home["source"])
    row = next(r for r in res["policies"] if r["policy"] == home["policy"])
    th = home["threshold"]
    expect = [[int(g >= th), int(w >= th)] for g, w in zip(row["gt_final_coverage_per_seed"],
                                                          row["wm_final_coverage_per_seed"])]
    assert home["episodes"] == expect
    v = res["summary"]["verdicts"]
    assert home["kappa_all_episodes"] == round(v["kappa"], 3)
    assert home["policy_agreement"] == round(v["per_policy"][home["policy"]]["agreement"], 3)


def test_two_runs_is_well_formed():
    two = _load("home_two_runs.json")
    assert len(two["fields"]) == 8
    assert all(len(f) == 8 for f in two["frames"])
    assert len(two["frames"]) > 50
    assert "Protocol 1.0" in two["source"]

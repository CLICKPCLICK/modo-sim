# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Ranking under policy-pool changes (issue #476) on a synthetic results folder."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import pool_stability as ps  # noqa: E402

NAMES = [f"p{i}" for i in range(6)]
GT = np.linspace(0.1, 0.9, 6)


def _write(path: Path, wm, first_seed=200000, names=NAMES, gt=GT, n=5):
    path.parent.mkdir(parents=True, exist_ok=True)
    pol = [{"policy": nm, "gt_final_coverage": float(g), "wm_final_coverage": float(w),
            "gt_final_coverage_per_seed": [float(g)] * n} for nm, g, w in zip(names, gt, wm)]
    path.write_text(json.dumps({"summary": {"first_seed": first_seed, "horizon": 150, "protocol": "1.0",
                                            "env_id": "ModoPushT-v0"}, "policies": pol}))


@pytest.fixture
def results(tmp_path):
    r = tmp_path / "results"
    _write(r / "t" / "perfect.json", GT)                                  # Spearman 1 on every subset
    _write(r / "t" / "swapped.json", GT[[1, 0, 2, 3, 4, 5]])              # one adjacent pair swapped
    _write(r / "t" / "frozen.json", np.full(6, 0.5))                      # undefined Spearman: ranks last
    _write(r / "other" / "a.json", GT, first_seed=900000)                 # another track
    p = r / "old" / "no_seed.json"
    _write(p, GT)
    d = json.loads(p.read_text())
    del d["summary"]["first_seed"]
    p.write_text(json.dumps(d))
    return r


def test_tracks_are_grouped_and_unknown_start_states_skipped(results):
    tracks, skipped = ps.load_results(results)
    assert sorted(len(v) for v in tracks.values()) == [1, 3]
    assert skipped == [{"file": "old/no_seed.json", "why": "no first seed recorded: start states unknown"}]


def test_stability_counts_by_hand(results):
    tracks, _ = ps.load_results(results)
    models = next(v for v in tracks.values() if len(v) == 3)
    s1 = ps.stability(models, NAMES, "spearman", 1)
    assert s1["sets"] == 6 and s1["top_kept"] == 1.0                      # perfect stays best
    # leaving out p0 or p1 removes the swapped pair: perfect and swapped tie, so the order changes
    assert s1["order_unchanged"] == pytest.approx(4 / 6, abs=1e-4)          # values are rounded to 4 decimals
    lab = {m["label"]: m for m in models}
    assert s1["models"]["perfect"]["min"] == pytest.approx(1.0) and s1["models"]["frozen"]["full"] is None
    assert s1["models"]["swapped"]["max"] == pytest.approx(1.0) and s1["models"]["swapped"]["min"] < 0.99
    # full order: perfect, swapped, frozen (last: undefined); neighbours only
    assert set(s1["neighbour_flips"]) == {"perfect vs swapped", "swapped vs frozen"}
    assert s1["neighbour_flips"]["swapped vs frozen"] == 0.0
    assert set(lab) == {"perfect", "swapped", "frozen"}
    s3 = ps.stability(models, NAMES, "mmrv", 3)
    assert s3["sets"] == 20 and s3["models"]["perfect"]["max"] == pytest.approx(0.0)


def test_run_and_table(results):
    res = ps.run(results, min_policies=4)
    t = next(t for t in res["tracks"] if len(t["models"]) == 3)
    assert [s["left_out"] for s in t["metrics"]["spearman"]] == [1, 2]   # 6 policies, never below 4
    text = ps.table(res)
    assert "| ModoPushT-v0, 6 policies, 5 start states from 200000 | 3 | 1 |" in text
    assert "1 result files were skipped" in text


def test_script_writes_and_checks(results, tmp_path):
    out, doc = tmp_path / "out.json", tmp_path / "doc.md"
    doc.write_text("x\n<!-- pool-stability -->\nold\n<!-- /pool-stability -->\n")
    args = ["--results", str(results), "--out", str(out), "--doc", str(doc)]
    assert ps.main(args + ["--check"]) == 1
    assert ps.main(args) == 0
    assert ps.main(args + ["--check"]) == 0
    assert "\nold\n" not in doc.read_text() and json.loads(out.read_text())["min_policies"] == 4
    _write(results / "t" / "new.json", GT[::-1])
    assert ps.main(args + ["--check"]) == 1
    with pytest.raises(SystemExit):
        ps.main(args + ["--min-policies", "2"])


def test_committed_outputs_are_up_to_date():
    assert ps.main(["--check"]) == 0

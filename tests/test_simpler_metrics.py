# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Ranking fidelity in SIMPLER units (issue #414): hand-computed values."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest

from modo_sim.bench.metrics import simpler_metrics, success_rate_mae

ROOT = Path(__file__).resolve().parents[1]
# success rates: physics g = (0.5, 0.75, 0), world model w = (0.25, 1, 0.25)
ROWS = [{"policy": "a", "gt_final_coverage_per_seed": [1, 1, 0, 0], "wm_final_coverage_per_seed": [1, 0, 0, 0]},
        {"policy": "b", "gt_final_coverage_per_seed": [1, 1, 1, 0], "wm_final_coverage_per_seed": [1, 1, 1, 1]},
        {"policy": "c", "gt_final_coverage_per_seed": [0, 0, 0, 0], "wm_final_coverage_per_seed": [0, 0, 1, 0]}]


def test_hand_computed_values():
    m = simpler_metrics(ROWS)
    assert m["true_success_rate"] == [0.5, 0.75, 0.0] and m["predicted_success_rate"] == [0.25, 1.0, 0.25]
    # MAE: every policy is 0.25 off
    assert m["success_rate_mae"] == pytest.approx(0.25)
    # MMRV: only c is ordered wrongly (tied with a by the model, 0.5 below it in truth): 0.5 / 3
    assert m["mmrv"] == pytest.approx(0.5 / 3)
    # Pearson: deviations g (1/12, 1/3, -5/12), w (-1/4, 1/2, -1/4): 0.25 / sqrt(7/24 * 3/8)
    assert m["pearson"] == pytest.approx(0.25 / math.sqrt(7 / 24 * 3 / 8))
    # Spearman: ranks g (1, 2, 0), w (0.5, 2, 0.5): 1.5 / sqrt(2 * 1.5)
    assert m["spearman"] == pytest.approx(1.5 / math.sqrt(3))
    # Kendall tau-b: 2 concordant, 0 discordant, one pair tied in w: 2 / sqrt(3 * 2)
    assert m["kendall_tau_b"] == pytest.approx(2 / math.sqrt(6))


def test_threshold_exclusion_and_input_checks():
    rows = [dict(r, gt_final_coverage_per_seed=[0.94 if x else 0 for x in r["gt_final_coverage_per_seed"]])
            for r in ROWS]
    assert simpler_metrics(rows)["true_success_rate"] == [0.0, 0.0, 0.0]          # below 0.95: no success
    assert simpler_metrics(ROWS, exclude=("c",))["policies"] == ["a", "b"]
    with pytest.raises(ValueError, match="two policies"):
        simpler_metrics(ROWS[:1])
    assert success_rate_mae([0.0, 1.0], [0.5, 0.5]) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        success_rate_mae([0.1, float("nan")], [0.1, 0.2])


def test_table_from_result_files(tmp_path):
    spec = importlib.util.spec_from_file_location("simpler_table", ROOT / "benchmarks" / "simpler_table.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    good = tmp_path / "r.json"
    good.write_text(json.dumps({"summary": {"world_model": "wm", "env_id": "ModoPushT-v0", "seeds": 4}, "policies": ROWS}))
    bad = tmp_path / "other.json"
    bad.write_text(json.dumps({"kind": "something else"}))
    out = tmp_path / "t.json"
    assert mod.main([str(good), str(bad), "--out", str(out)]) == 0
    rows = json.loads(out.read_text())["rows"]
    assert rows[0]["mmrv"] == pytest.approx(0.5 / 3) and "skipped" in rows[1]
    assert "| r.json | wm | ModoPushT-v0 | 3 |" in mod.table(rows)
    assert mod.main([str(bad)]) == 1
    real = sorted((ROOT / "research" / "results" / "push_t").glob("*.json"))
    done = [r for r in (mod.row(p) for p in real) if "skipped" not in r]
    assert done and all(0.0 <= r["success_rate_mae"] <= 1.0 for r in done)    # committed results are readable

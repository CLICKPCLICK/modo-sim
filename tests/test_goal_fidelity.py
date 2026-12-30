# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Per-goal fidelity (#433) on a 2-goal fixture."""

import json
import math

from modo_sim.bench.goal_fidelity import goal_features_for_seeds, main, per_goal_rows, report

FEATS = [{"goal_x": 0.0, "goal_y": 0.01, "goal_yaw": 0.1, "goal_dist_centre": 0.01, "start_dist": 0.05,
          "start_yaw_gap": 0.2},
         {"goal_x": 0.1, "goal_y": 0.1, "goal_yaw": 3.0, "goal_dist_centre": 0.14, "start_dist": 0.12,
          "start_yaw_gap": 2.5}]


def _fixture():
    # three policies x two goals; the model is right on goal 0 and wrong on goal 1
    gt = [[0.99, 0.97], [0.50, 0.96], [0.20, 0.10]]
    wm = [[0.98, 0.50], [0.60, 0.40], [0.10, 0.96]]
    return {"summary": {"world_model": "fake", "env_id": "ModoPushTGoal-v0", "first_seed": 200000},
            "policies": [{"policy": f"p{i}", "gt_final_coverage_per_seed": g, "wm_final_coverage_per_seed": w}
                         for i, (g, w) in enumerate(zip(gt, wm))]}


def test_per_goal_rows():
    rows = per_goal_rows(_fixture(), FEATS)
    assert [r["seed"] for r in rows] == [200000, 200001]
    assert rows[0]["agreement"] == 1.0 and rows[0]["false_fails"] == 0
    assert rows[1]["false_fails"] == 2 and rows[1]["false_passes"] == 1
    assert math.isclose(rows[0]["spearman"], 1.0)
    assert rows[1]["spearman"] < 0


def test_report_lists_worst_goal_first(tmp_path):
    rep = report(_fixture(), FEATS, top=1, n_boot=50)
    assert rep["worst_goals"][0]["seed"] == 200001
    g = rep["groups"]["start_dist"]
    assert g["below_median"]["goals"] == 1 and g["above_median"]["goals"] == 1
    assert g["above_median"]["pass_bias"] < 0


def test_features_and_cli(tmp_path):
    f = goal_features_for_seeds([200000, 200001])
    assert len(f) == 2 and all(0 <= r["goal_dist_centre"] < 0.2 for r in f)
    p = tmp_path / "r.json"
    p.write_text(json.dumps(_fixture()))
    out = tmp_path / "rep.json"
    assert main([str(p), "--top", "2", "--bootstrap", "20", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["goals"] == 2

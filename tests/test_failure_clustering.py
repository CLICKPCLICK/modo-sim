# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Failure clustering (issue #436): synthetic result files, k-means, physics grouping, committed outputs."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("failure_clustering", ROOT / "benchmarks" / "failure_clustering.py")
fc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fc)

POL = ["a", "b"]


def _write(path, gt, wm):
    rows = [{"policy": p, "gt_final_coverage_per_seed": list(g), "wm_final_coverage_per_seed": list(w)}
            for p, g, w in zip(POL, gt, wm)]
    path.write_text(json.dumps({"summary": {}, "policies": rows}))
    return path


def _features(n, first=10):
    return {first + i: {f: float(i if f == "t_goal_distance_cm" else 0.0) for f in fc.FEATURES} for i in range(n)}


def test_error_rates_and_fooled_all(tmp_path):
    gt = [[0.99, 0.99, 0.1, 0.1], [0.99, 0.1, 0.1, 0.1]]
    m1 = _write(tmp_path / "m1.json", gt, [[0.5, 0.99, 0.1, 0.1], [0.99, 0.1, 0.1, 0.1]])   # wrong: a@0
    m2 = _write(tmp_path / "m2.json", gt, [[0.5, 0.5, 0.1, 0.1], [0.99, 0.1, 0.1, 0.1]])    # wrong: a@0, a@1
    res = fc.analyse([m1, m2], _features(4), first_seed=10, k=2)
    st = {s["seed"]: s for s in res["states"]}
    assert st[10]["error_rate"] == pytest.approx(0.5) and st[10]["fooled_all_policies"] == ["a"]
    assert st[11]["error_rate"] == pytest.approx(0.25) and st[11]["fooled_all_policies"] == []
    assert st[12]["error_rate"] == 0 and res["fooled_all_pairs"] == 1 and res["hardest"][0] == 10
    assert res["fooled_all_by_policy"] == {"a": 1, "b": 0}
    assert res["clusters"][0]["error_rate"] >= res["clusters"][1]["error_rate"]   # cluster 0 = hardest


def test_shared_physics_keeps_the_largest_group(tmp_path):
    gt = [[0.99, 0.1], [0.1, 0.1]]
    other = [[0.1, 0.1], [0.1, 0.1]]
    a = _write(tmp_path / "a.json", gt, gt)
    b = _write(tmp_path / "b.json", gt, gt)
    c = _write(tmp_path / "c.json", other, other)
    keep, left = fc.shared_physics([a, b, c])
    assert keep == [a, b] and left == ["c.json"]
    with pytest.raises(ValueError, match="other physics"):
        fc.verdict_errors([a, c])


def test_kmeans_separates_two_blobs():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 0.1, (10, 2)), rng.normal(5, 0.1, (10, 2))])
    lab = fc.kmeans(X, 2)
    assert len(set(lab[:10])) == 1 and len(set(lab[10:])) == 1 and lab[0] != lab[10]


def test_committed_outputs_are_up_to_date():
    assert fc.main(["--check"]) == 0

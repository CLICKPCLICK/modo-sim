# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""compare_models: a model compared with itself is a coin flip; files from other start states are refused."""

import importlib.util
import json
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("compare_models", Path(__file__).parents[1] / "benchmarks/compare_models.py")
cm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cm)


def _write(path, gt, wm):
    rows = [{"policy": f"p{i}", "gt_final_coverage_per_seed": g, "wm_final_coverage_per_seed": w}
            for i, (g, w) in enumerate(zip(gt, wm))]
    path.write_text(json.dumps({"policies": rows}))
    return path


def test_self_comparison_is_even(tmp_path):
    gt = [[0.1, 0.2, 0.3], [0.5, 0.4, 0.6], [0.9, 0.8, 1.0], [0.3, 0.1, 0.2]]
    wm = [[0.2, 0.2, 0.1], [0.4, 0.5, 0.5], [0.8, 0.9, 0.9], [0.4, 0.2, 0.3]]
    a = _write(tmp_path / "a.json", gt, wm)
    r = cm.compare(a, a, n_boot=200)
    assert r["p_a_better"] == 0.5 and r["diff_mean"] == 0.0 and r["metric_a"] == r["metric_b"]


def test_different_start_states_are_refused(tmp_path):
    gt = [[0.1, 0.2], [0.5, 0.4], [0.9, 0.8]]
    a = _write(tmp_path / "a.json", gt, gt)
    b = _write(tmp_path / "b.json", [[0.1, 0.3], [0.5, 0.4], [0.9, 0.8]], gt)
    with pytest.raises(ValueError, match="true scores differ"):
        cm.compare(a, b, n_boot=50)

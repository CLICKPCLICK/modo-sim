# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import verdict_calibration as vc  # noqa: E402


def _file(tmp, name, G, W):
    rows = [{"policy": f"p{i}", "gt_final_coverage_per_seed": list(g), "wm_final_coverage_per_seed": list(w)}
            for i, (g, w) in enumerate(zip(G, W))]
    p = tmp / name
    p.write_text(json.dumps({"summary": {"first_seed": 0}, "policies": rows}))
    return str(p)


def test_a_constant_offset_is_found_and_carries_to_held_out_starts(tmp_path):
    rng = np.random.default_rng(0)
    G = rng.uniform(0.8, 1.0, (4, 60))
    shift = 0.05  # the model reads every episode 5 points low
    dev = _file(tmp_path, "dev.json", G[:, :30], G[:, :30] - shift)
    test = _file(tmp_path, "test.json", G[:, 30:], G[:, 30:] - shift)
    r = vc.calibrate(dev, test)
    assert abs(r["fitted_model_threshold"] - (0.95 - shift)) <= 0.011
    assert r["test_at_0.95"]["kappa"] < 0.5 < r["test_at_fitted"]["kappa"]


def test_perfect_model_keeps_the_task_threshold(tmp_path):
    G = np.random.default_rng(1).uniform(0.8, 1.0, (3, 40))
    p = _file(tmp_path, "same.json", G, G)
    r = vc.calibrate(p, p)
    assert r["fitted_model_threshold"] == 0.95 and r["test_at_fitted"]["kappa"] == 1.0

# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Bias against policy strength by expert dose."""

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

import bias_vs_strength as bvs  # noqa: E402


def test_slope_sign_on_a_fixture():
    def pol(name, g, w):
        return {"policy": name, "gt_final_coverage": g, "wm_final_coverage": w}

    doc = {"policies": [pol("expert_eps0", 0.9, 0.6), pol("dp_a", 0.5, 0.45), pol("random", 0.1, 0.1),
                        pol("hold", 0.05, 0.05)]}
    s = bvs.file_scores(doc)
    assert s["slope"] < 0 and np.isclose(s["bias_planner"], -0.3) and np.isclose(s["bias_diffusion_policy"], -0.05)


def test_committed_outputs_up_to_date():
    assert bvs.main(["--check"]) == 0

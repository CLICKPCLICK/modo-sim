# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from fidelity import bootstrap_ci  # noqa: E402


def _rows(means_gt, means_wm, noise, n=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for k, (g, w) in enumerate(zip(means_gt, means_wm)):
        rows.append({"policy": f"p{k}", "gt_final_coverage_per_seed": list(g + rng.normal(0, noise, n)),
                     "wm_final_coverage_per_seed": list(w + rng.normal(0, noise, n))})
    return rows


def test_well_separated_policies_give_tight_interval():
    ci = bootstrap_ci(_rows([0.1, 0.3, 0.5, 0.7, 0.9], [0.1, 0.3, 0.5, 0.7, 0.9], 0.02), n_boot=300)
    assert ci["spearman"][0] > 0.99
    assert ci["mmrv"][1] < 1e-9


def test_close_policies_give_wide_interval():
    ci = bootstrap_ci(_rows([0.50, 0.51, 0.52, 0.53, 0.54], [0.50, 0.51, 0.52, 0.53, 0.54], 0.10), n_boot=300)
    assert ci["spearman"][1] - ci["spearman"][0] > 0.5


def test_old_results_without_per_seed_values():
    assert bootstrap_ci([{"policy": "a", "gt_final_coverage": 0.5, "wm_final_coverage": 0.4}]) is None


def test_core_interval_leaves_out_the_anchors():
    rows = _rows([0.50, 0.51, 0.52, 0.53, 0.0, 0.9], [0.50, 0.51, 0.52, 0.53, 0.0, 0.9], 0.10)
    rows[4]["policy"], rows[5]["policy"] = "hold", "random"
    full = bootstrap_ci(rows, n_boot=200)
    core = bootstrap_ci(rows, n_boot=200, exclude=("random", "hold"))
    # the two far-apart anchors make the full pool look easy; without them the interval is wide
    assert full["spearman"][0] > core["spearman"][0]
    assert bootstrap_ci(rows[:4], n_boot=50, exclude=("p0", "p1")) is None  # fewer than three left
    assert bootstrap_ci(rows[:2], n_boot=50) is not None  # no exclude: unchanged behaviour

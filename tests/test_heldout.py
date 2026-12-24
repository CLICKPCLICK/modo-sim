# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Held-out policy family: deterministic, and scored like any other policy by the benchmark."""

import numpy as np

from modo_sim.bench.fidelity import make_policy, run_benchmark, run_ground_truth


def test_heldout_policies_are_deterministic():
    for spec in (("cem", 0.25), ("chase", 0.25)):
        a = run_ground_truth(make_policy(spec), 200_000, 10, 4)[4]
        b = run_ground_truth(make_policy(spec), 200_000, 10, 4)[4]
        assert np.allclose(a, b), spec


def test_heldout_policies_in_benchmark(tmp_path):
    res = run_benchmark("oracle-true-velocity", cem_eps=(0.0,), chase_eps=(0.0,), references=False, seeds=1, horizon=12,
                        bootstrap=0, protocol="1.0", gt_cache=tmp_path)
    rows = res["policies"]
    assert {"cem_eps0", "chase_eps0"} <= {r["policy"] for r in rows}
    for r in rows:
        assert abs(r["gt_final_coverage"] - r["wm_final_coverage"]) < 1e-6, r

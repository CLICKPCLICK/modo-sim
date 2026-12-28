# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Soft ground truth from repeats per start state (issue #426): metrics and the benchmark option."""

from __future__ import annotations

import numpy as np
import pytest

from modo_sim.bench import soft_truth as st
from modo_sim.bench.fidelity import make_policy, run_benchmark, run_ground_truth


def test_metrics_hand_computed():
    p = [1.0, 0.5, 0.0, 0.25]
    wm = [0.97, 0.99, 0.10, 0.96]                       # verdicts: pass, pass, fail, pass
    m = st.soft_verdict_metrics(p, wm, 0.95)
    assert m["brier"] == pytest.approx((0 + 0.25 + 0 + 0.5625) / 4)
    assert m["brier_floor"] == pytest.approx((0 + 0.25 + 0 + 0.1875) / 4)
    assert m["expected_agreement"] == pytest.approx((1 + 0.5 + 1 + 0.25) / 4)
    assert m["agreement_ceiling"] == pytest.approx((1 + 0.5 + 1 + 0.75) / 4)
    assert m["uncertain_share"] == pytest.approx(0.5)
    # verdict 1 on three episodes with mean p 7/12, verdict 0 on one with p 0: ECE = 3/4 * 5/12
    assert m["ece"] == pytest.approx(0.75 * (1 - 7 / 12))
    assert sum(b["n"] for b in m["reliability"]) == 4
    perfect = st.soft_verdict_metrics([1.0, 0.0], [1.0, 0.0], 0.95)
    assert perfect["brier"] == 0.0 and perfect["ece"] == 0.0 and perfect["expected_agreement"] == 1.0
    with pytest.raises(ValueError):
        st.soft_verdict_metrics([0.5], [0.9, 0.9], 0.95)


def test_unperturbed_copy_is_the_benchmark_episode_and_offsets_are_tiny():
    cov = st.perturbed_coverage(make_policy(("chase", 0.0)), 200_000, 20, np.zeros(3), "ModoPushT-v0")
    gt = run_ground_truth(make_policy(("chase", 0.0)), 200_000, 20, 4)[4][-1]
    assert abs(cov - gt) < 1e-9
    o = st.offsets(200_000, 8)
    assert o.shape == (8, 3) and np.all(np.hypot(o[:, 0], o[:, 1]) <= st.RADIUS)


def test_probabilities_count_the_original_and_use_the_store():
    class Store(dict):
        def get_json(self, k):
            return self.get(k)

        def put_json(self, k, v):
            self[k] = v

    store = Store({"0:soft:5": [0.99, 0.10, 0.96]})                 # three stored copies, two passes
    assert st.success_probabilities(None, [5], [0.97], 30, 3, 0.95, "ModoPushT-v0", store=store, key="0") == [0.75]


def test_benchmark_option_adds_soft_labels_and_keeps_the_rest():
    kw = dict(seeds=2, horizon=12, bootstrap=0, references=False, expert_eps=[], extra_specs=[("chase", 0.0),
              ("hold",)], verbose=False)
    soft = run_benchmark("oracle", repeats=2, **kw)
    plain = run_benchmark("oracle", **kw)
    assert "soft_verdicts" not in plain["summary"] and all("gt_success_prob_per_seed" not in r for r in plain["policies"])
    sv = soft["summary"]["soft_verdicts"]
    assert sv["repeats"] == 2 and sv["episodes"] == 4 and 0.0 <= sv["brier"] <= 1.0
    for a, b in zip(soft["policies"], plain["policies"]):
        assert a["gt_final_coverage_per_seed"] == b["gt_final_coverage_per_seed"]
        assert all(p in (0.0, 1 / 3, 2 / 3, 1.0) or abs(p * 3 - round(p * 3)) < 1e-9 for p in a["gt_success_prob_per_seed"])
    with pytest.raises(ValueError, match="repeats"):
        run_benchmark("oracle", repeats=-1, **kw)

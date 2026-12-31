# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The worked PEE example on docs/benchmark/metrics.md is what physics_episode_equivalent returns (issue #284)."""

import numpy as np

from modo_sim.bench.metrics import physics_episode_equivalent


def _data():
    rng = np.random.default_rng(1)
    true = np.array([0.8, 0.6, 0.4])
    gt = np.clip(true[:, None] + rng.normal(0, 0.25, (3, 20)), 0, 1).round(2)
    model_a = np.clip(gt + rng.normal(0, 0.05, (3, 20)), 0, 1).round(2)
    model_b = np.clip(np.array([0.55, 0.62, 0.45])[:, None] + rng.normal(0, 0.05, (3, 20)), 0, 1).round(2)
    return gt, model_a, model_b


def test_worked_example_numbers():
    gt, a, b = _data()
    np.testing.assert_allclose(gt.mean(1).round(2), [0.81, 0.58, 0.36])
    np.testing.assert_allclose(a.mean(1).round(2), [0.80, 0.58, 0.36])
    np.testing.assert_allclose(b.mean(1).round(2), [0.54, 0.61, 0.46])
    ra = physics_episode_equivalent(gt, a, n_rep=300, seed=0)
    rb = physics_episode_equivalent(gt, b, n_rep=300, seed=0)
    assert ra["pee"] is None and ra["pee_lower_bound"] == 10 and round(ra["wm_metric"], 2) == 1.00
    assert rb["pee"] == 1 and round(rb["wm_metric"], 2) == 0.50
    curve = np.round(ra["physics_curve"], 2)
    assert [curve[k - 1] for k in (1, 2, 3, 5, 10)] == [0.73, 0.83, 0.90, 0.97, 1.00]

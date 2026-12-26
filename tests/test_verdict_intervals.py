# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Clustered intervals for episode verdicts, the weak-verdict flag and the CLI warning (audit P1-02, P2-11)."""

from __future__ import annotations

import numpy as np

from modo_sim.bench.verdicts import WEAK_KAPPA, verdict_agreement, verdict_intervals, verdicts_from_rows
from modo_sim.cli import weak_verdict_warning


def _grid(n_policies=6, n_starts=60, flip=0.15, seed=0):
    rng = np.random.default_rng(seed)
    G = [rng.random(n_starts) < 0.4 for _ in range(n_policies)]
    W = [np.where(rng.random(n_starts) < flip, ~g, g) for g in G]
    return G, W


def test_interval_contains_the_point_estimate_and_is_reproducible():
    G, W = _grid()
    v = verdict_agreement(np.concatenate(G), np.concatenate(W))
    ci = verdict_intervals(G, W)
    assert ci["kappa"][0] <= v["kappa"] <= ci["kappa"][1]
    assert ci["false_fail_rate"][0] <= v["false_fail_rate"] <= ci["false_fail_rate"][1]
    assert verdict_intervals(G, W) == ci
    assert ci["n_dropped"]["kappa"] == 0


def test_clustering_widens_the_interval_when_start_states_drive_the_verdicts():
    # Every policy gets the same verdicts on a start state (hard and easy layouts): episodes are not independent.
    rng = np.random.default_rng(1)
    base = rng.random(40) < 0.5
    flip = rng.random(40) < 0.2
    G = [base.copy() for _ in range(8)]
    W = [np.where(flip, ~base, base) for _ in range(8)]
    clustered = verdict_intervals(G, W)
    naive = verdict_intervals([np.concatenate(G)], [np.concatenate(W)])   # 320 "independent" episodes
    width = lambda c: c["kappa"][1] - c["kappa"][0]  # noqa: E731
    assert width(clustered) > 1.5 * width(naive)


def test_unequal_start_states_give_no_interval():
    assert verdict_intervals([np.ones(5, bool)], [np.ones(4, bool)]) is None


def test_rows_get_weak_flag_and_interval():
    G, W = _grid()
    rows = [{"policy": f"p{i}", "g": g.astype(float), "w": w.astype(float)} for i, (g, w) in enumerate(zip(G, W))]
    v = verdicts_from_rows(rows, "g", "w")
    assert v["weak"] == (v["kappa"] < WEAK_KAPPA) and "kappa" in v["ci95"]


def test_warning_lines():
    assert weak_verdict_warning({"kappa": 0.8}) == []
    assert "weak" in weak_verdict_warning({"kappa": 0.2})[0]
    assert "undefined" in weak_verdict_warning({"kappa": None})[0]

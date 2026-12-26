# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Public metrics refuse inputs that cannot be ranked, and ppi_mean reports cross-fitting truthfully."""

from __future__ import annotations

import numpy as np
import pytest

from modo_sim.bench.metrics import (auroc, kendall_tau_b, mmrv, pairwise_agreement, pearson, ppi_mean,
                                    spearman)

PAIRED = [spearman, pearson, kendall_tau_b, pairwise_agreement, mmrv]


@pytest.mark.parametrize("fn", PAIRED)
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_scores_are_refused(fn, bad):
    with pytest.raises(ValueError, match="non-finite"):
        fn([1.0, bad, 2.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="non-finite"):
        fn([1.0, 2.0, 3.0], [1.0, bad, 2.0])


@pytest.mark.parametrize("fn", PAIRED)
def test_unequal_lengths_and_2d_are_refused(fn):
    with pytest.raises(ValueError, match="differ in length"):
        fn([1.0, 2.0, 3.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="one-dimensional"):
        fn([[1.0, 2.0], [3.0, 4.0]], [[1.0, 2.0], [3.0, 4.0]])


@pytest.mark.parametrize("fn", PAIRED)
def test_finite_results_unchanged(fn):
    x, y = [0.1, 0.4, 0.4, 0.9, 0.2], [0.2, 0.3, 0.5, 0.8, 0.1]
    assert np.isfinite(fn(x, y))
    assert fn(np.array(x), np.array(y)) == fn(x, y)


def test_auroc_checks_scores_and_lengths():
    with pytest.raises(ValueError, match="non-finite"):
        auroc([0.1, np.nan, 0.9], [False, True, True])
    with pytest.raises(ValueError, match="differ in length"):
        auroc([0.1, 0.5, 0.9], [False, True])
    assert auroc([0.1, 0.5, 0.9], [False, True, True]) == 1.0


def test_constant_input_is_still_nan_not_an_error():
    # a frozen world model predicts the same score for every policy: that is a valid result (NaN), not bad input
    assert np.isnan(spearman([0.5, 0.5, 0.5], [0.1, 0.2, 0.3]))


@pytest.mark.parametrize("n,expected", [(2, False), (3, False), (4, True), (6, True)])
def test_ppi_cross_fit_flag_matches_what_was_done(n, expected):
    rng = np.random.default_rng(n)
    g = rng.random(n)
    w = g + 0.1 * rng.random(n)
    out = ppi_mean(g, w, rng.random(20), cross_fit=True)
    assert out["cross_fit"] is expected
    assert ("cross_fit_reason" in out) is (not expected)


def test_ppi_cross_fit_flag_with_fixed_lam_and_default():
    g, w = [0.1, 0.5, 0.9, 0.3], [0.2, 0.4, 0.8, 0.3]
    fixed = ppi_mean(g, w, [0.5] * 10, lam=0.5, cross_fit=True)
    assert fixed["cross_fit"] is False and fixed["cross_fit_reason"] == "lam was fixed"
    default = ppi_mean(g, w, [0.5] * 10)
    assert default["cross_fit"] is False and "cross_fit_reason" not in default


def test_ppi_refuses_non_finite():
    with pytest.raises(ValueError, match="non-finite"):
        ppi_mean([0.1, np.nan, 0.3], [0.1, 0.2, 0.3], [0.2] * 5)

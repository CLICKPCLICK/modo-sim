# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Property tests for the public metrics in ``modo_sim.bench.metrics`` (issue #484).

Instead of a new dependency, a small seeded generator draws a few hundred score vectors per property: various
lengths, ties (scores rounded to a coarse grid), constant vectors and wide value ranges. Every property is checked
on every draw, and the failing draw is named in the assertion message, so a failure is reproducible from its case
index alone. The whole file runs in a few seconds on CPU.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
import math

import numpy as np
import pytest
from scipy import stats

from modo_sim.bench.metrics import (
    auroc,
    core_metrics,
    holm,
    kendall_tau_b,
    mmrv,
    pairwise_agreement,
    pearson,
    spearman,
)

N_CASES = 300
RANK_METRICS = {"spearman": spearman, "kendall_tau_b": kendall_tau_b, "pearson": pearson}
ALL_PAIR_METRICS: dict[str, Callable] = {**RANK_METRICS, "pairwise_agreement": pairwise_agreement, "mmrv": mmrv}


def _vector(rng: np.random.Generator, n: int) -> np.ndarray:
    kind = rng.integers(4)
    if kind == 0:                                   # continuous scores in [0, 1], like coverage
        return rng.random(n)
    if kind == 1:                                   # many ties: a coarse grid
        return np.round(rng.random(n) * rng.integers(1, 4)) / 4
    if kind == 2:                                   # wide range
        return rng.normal(0, 10.0 ** rng.integers(-3, 4), n)
    return np.full(n, rng.random()) if rng.random() < 0.5 else rng.integers(0, 3, n).astype(float)


def cases(seed: int, n_min: int = 2, n_max: int = 14) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    for i in range(N_CASES):
        n = int(rng.integers(n_min, n_max + 1))
        yield i, _vector(rng, n), _vector(rng, n)


def _same(a: float, b: float, tol: float = 1e-9) -> bool:
    return (math.isnan(a) and math.isnan(b)) or abs(a - b) <= tol


def _increasing(rng: np.random.Generator, v: np.ndarray) -> np.ndarray:
    """A strictly increasing transform of ``v`` (keeps order and ties)."""
    return np.exp(v / (np.abs(v).max() + 1)) * rng.uniform(0.5, 3) + rng.normal()


# ---------------------------------------------------------------- agreement with reference implementations


def test_rank_metrics_match_scipy():
    for i, x, y in cases(1):
        constant = np.ptp(x) == 0 or np.ptp(y) == 0
        for name, fn, ref in (("spearman", spearman, lambda a, b: stats.spearmanr(a, b)[0]),
                              ("kendall_tau_b", kendall_tau_b, lambda a, b: stats.kendalltau(a, b)[0]),
                              ("pearson", pearson, lambda a, b: stats.pearsonr(a, b)[0])):
            got = fn(x, y)
            if constant:
                assert math.isnan(got), (name, i)
                continue
            if name == "pearson" and len(x) < 2:
                continue
            assert _same(got, float(ref(x, y)), 1e-7), (name, i, x, y)


def test_auroc_matches_mann_whitney_and_flips():
    rng = np.random.default_rng(2)
    for i in range(N_CASES):
        n = int(rng.integers(2, 20))
        score = _vector(rng, n)
        label = rng.random(n) < rng.uniform(0.1, 0.9)
        got = auroc(score, label)
        n_pos, n_neg = int(label.sum()), int((~label).sum())
        if n_pos == 0 or n_neg == 0:
            assert math.isnan(got), i
            continue
        u = stats.mannwhitneyu(score[label], score[~label]).statistic
        assert _same(got, u / (n_pos * n_neg)), i
        assert 0.0 <= got <= 1.0 and _same(got + auroc(-score, label), 1.0), i


# ---------------------------------------------------------------- bounds, symmetry, invariances


def test_bounds():
    for i, x, y in cases(3):
        for name in RANK_METRICS:
            v = RANK_METRICS[name](x, y)
            assert math.isnan(v) or -1 - 1e-12 <= v <= 1 + 1e-12, (name, i)
        pa = pairwise_agreement(x, y)
        assert math.isnan(pa) or 0.0 <= pa <= 1.0, i
        m = mmrv(x, y)
        assert 0.0 <= m <= np.ptp(x) + 1e-12, i      # a violation never exceeds the true score range


def test_symmetry_and_sign():
    for i, x, y in cases(4):
        for name, fn in RANK_METRICS.items():
            assert _same(fn(x, y), fn(y, x)), (name, i)
            assert _same(fn(x, -y), -fn(x, y)) or math.isnan(fn(x, y)), (name, i)


def test_perfect_agreement():
    rng = np.random.default_rng(5)
    for i, x, _ in cases(5):
        if np.ptp(x) == 0:
            continue
        z = _increasing(rng, x)                       # same order and ties as x
        assert _same(spearman(x, z), 1.0) and _same(kendall_tau_b(x, z), 1.0), i
        assert _same(pairwise_agreement(x, z), 1.0), i
        assert mmrv(x, z) == 0.0, i


def test_rank_metrics_ignore_increasing_transforms():
    rng = np.random.default_rng(6)
    for i, x, y in cases(6):
        x2, y2 = _increasing(rng, x), _increasing(rng, y)
        for name, fn in (("spearman", spearman), ("kendall_tau_b", kendall_tau_b)):
            assert _same(fn(x, y), fn(x2, y2)), (name, i)
        # the prediction enters pairwise agreement and MMRV only through its order
        assert _same(pairwise_agreement(x, y), pairwise_agreement(x, y2)), i
        assert _same(mmrv(x, y), mmrv(x, y2)), i


def test_permutation_invariance():
    rng = np.random.default_rng(7)
    for i, x, y in cases(7):
        p = rng.permutation(len(x))
        for name, fn in ALL_PAIR_METRICS.items():
            assert _same(fn(x, y), fn(x[p], y[p])), (name, i)


def test_mmrv_scales_with_the_true_scores():
    rng = np.random.default_rng(8)
    for i, x, y in cases(8):
        c = float(rng.uniform(0.1, 10))
        assert _same(mmrv(c * x, y), c * mmrv(x, y), 1e-9 * max(1.0, c * np.ptp(x))), i


def test_tolerance_only_removes_pairs():
    """A larger tie tolerance leaves out more true near-ties; the pairs it keeps are scored the same way."""
    for i, x, y in cases(9):
        def counted(tol):
            return [(a, b) for a in range(len(x)) for b in range(a + 1, len(x)) if abs(x[a] - x[b]) > tol]
        for tol in (0.0, 0.02, 0.1):
            pairs = counted(tol)
            got = pairwise_agreement(x, y, tol=tol)
            if not pairs:
                assert math.isnan(got), (i, tol)
                continue
            ok = sum(np.sign(y[a] - y[b]) == np.sign(x[a] - x[b]) for a, b in pairs)
            assert _same(got, ok / len(pairs)), (i, tol)


def test_constant_sides_give_nan_not_a_number():
    for n in range(2, 8):
        c, v = np.full(n, 0.4), np.linspace(0, 1, n)
        for name, fn in RANK_METRICS.items():
            assert math.isnan(fn(c, v)) and math.isnan(fn(v, c)), (name, n)
        assert math.isnan(pairwise_agreement(c, v))           # every true pair is a tie
        assert mmrv(v, c) > 0 and mmrv(c, v) == 0.0          # a model that cannot separate is penalised


# ---------------------------------------------------------------- refusal of bad input


@pytest.mark.parametrize("name", sorted(ALL_PAIR_METRICS))
def test_nan_inf_length_and_shape_are_refused(name):
    fn = ALL_PAIR_METRICS[name]
    rng = np.random.default_rng(10)
    for i in range(50):
        n = int(rng.integers(2, 10))
        x, y = rng.random(n), rng.random(n)
        bad = x.copy()
        bad[rng.integers(n)] = [np.nan, np.inf, -np.inf][i % 3]
        for args in ((bad, y), (y, bad)):
            with pytest.raises(ValueError, match="non-finite"):
                fn(*args)
        with pytest.raises(ValueError, match="length"):
            fn(x, y[:-1])
        with pytest.raises(ValueError, match="one-dimensional"):
            fn(x.reshape(1, -1), y.reshape(1, -1))


def test_auroc_refuses_bad_scores():
    with pytest.raises(ValueError, match="non-finite"):
        auroc([0.1, np.nan, 0.3], [True, False, True])
    with pytest.raises(ValueError, match="length"):
        auroc([0.1, 0.2], [True, False, True])


# ---------------------------------------------------------------- multiple testing and the core pool


def test_holm_adjustment_properties():
    rng = np.random.default_rng(11)
    for i in range(N_CASES):
        p = rng.random(int(rng.integers(1, 12))) ** rng.uniform(0.5, 3)
        adj = np.asarray(holm(p))
        assert adj.shape == p.shape and np.all(adj >= p - 1e-15) and np.all(adj <= 1.0), i
        order = np.argsort(p, kind="mergesort")
        assert np.all(np.diff(adj[order]) >= -1e-15), i       # adjusted p keeps the order of the raw p
        assert _same(float(adj[order[0]]), min(1.0, len(p) * float(p[order[0]]))), i


def test_core_metrics_equal_the_metrics_on_the_kept_policies():
    rng = np.random.default_rng(12)
    for i in range(100):
        n = int(rng.integers(3, 10))
        names = [f"p{k}" for k in range(n)] + ["random", "hold"]
        gt, wm = _vector(rng, n + 2), _vector(rng, n + 2)
        rows = [{"policy": nm, "gt_final_coverage": float(g), "wm_final_coverage": float(w)}
                for nm, g, w in zip(names, gt, wm)]
        core = core_metrics(rows)
        assert core["n_policies"] == n and set(core["excluded"]) == {"random", "hold"}, i
        assert _same(core["spearman"], spearman(gt[:n], wm[:n])), i
        assert _same(core["mmrv"], mmrv(gt[:n], wm[:n])), i
        assert _same(core["pairwise_agreement"], pairwise_agreement(gt[:n], wm[:n])), i


def test_regression_pearson_of_a_rounded_constant_is_nan():
    """Bug found by these properties: [0.4, 0.4, 0.4] has std() of about 6e-17, so pearson returned about 0
    instead of NaN. A frozen world model gives every policy the same score, which is exactly this case."""
    frozen = [0.4, 0.4, 0.4]
    assert np.std(frozen) > 0                   # the rounding that hid the constant
    assert math.isnan(pearson(frozen, [0.1, 0.5, 0.9]))
    assert math.isnan(pearson([0.1, 0.5, 0.9], frozen))
    assert math.isnan(spearman(frozen, [0.1, 0.5, 0.9]))

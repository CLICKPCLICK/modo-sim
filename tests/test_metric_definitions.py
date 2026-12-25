# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The formulas on docs/benchmark/metrics.md, computed independently, equal the benchmark's own functions."""

import itertools

import numpy as np
import pytest

from modo_sim.bench.metrics import kendall_tau_b, mmrv, pairwise_agreement, spearman
from modo_sim.bench.verdicts import extra_verdict_metrics, verdict_agreement

stats = pytest.importorskip("scipy.stats")

CASES = [
    ([0.2, 0.5, 0.9, 0.4, 0.7], [0.3, 0.4, 0.8, 0.5, 0.6]),
    ([0.1, 0.1, 0.6, 0.8, 0.8, 0.3], [0.2, 0.3, 0.5, 0.5, 0.9, 0.1]),   # ties on both sides
    ([0.9, 0.7, 0.5, 0.3], [0.1, 0.3, 0.5, 0.7]),                       # reversed
]


@pytest.mark.parametrize("g,w", CASES)
def test_ranking_metrics_match_the_documented_formulas(g, w):
    g, w = np.array(g), np.array(w)
    assert spearman(g, w) == pytest.approx(stats.spearmanr(g, w).statistic)
    assert kendall_tau_b(g, w) == pytest.approx(stats.kendalltau(g, w).statistic)

    pairs = [(i, j) for i, j in itertools.combinations(range(len(g)), 2) if abs(g[i] - g[j]) > 0]
    pa = np.mean([np.sign(w[i] - w[j]) == np.sign(g[i] - g[j]) for i, j in pairs])
    assert pairwise_agreement(g, w) == pytest.approx(pa)

    worst = [max([abs(g[i] - g[j]) for j in range(len(g)) if (w[i] < w[j]) != (g[i] < g[j])], default=0.0)
             for i in range(len(g))]
    assert mmrv(g, w) == pytest.approx(np.mean(worst))


def test_frozen_world_is_penalised_by_mmrv():
    g = np.array([0.2, 0.5, 0.9])
    assert mmrv(g, np.full(3, 0.4)) > 0          # equal imagined scores, different true scores
    assert mmrv(np.full(3, 0.4), g) == 0          # equal true scores never form a violation


def test_verdict_metrics_match_the_documented_formulas():
    rng = np.random.default_rng(0)
    gp, wp = rng.random(200) < 0.3, rng.random(200) < 0.25
    v = verdict_agreement(gp, wp)
    tp, tn = int(np.sum(gp & wp)), int(np.sum(~gp & ~wp))
    fp, fn = int(np.sum(~gp & wp)), int(np.sum(gp & ~wp))
    n = tp + tn + fp + fn
    pg, pw = (tp + fn) / n, (tp + fp) / n
    po, pe = (tp + tn) / n, pg * pw + (1 - pg) * (1 - pw)
    assert v["agreement"] == pytest.approx(po)
    assert v["chance_agreement"] == pytest.approx(pe)
    assert v["kappa"] == pytest.approx((po - pe) / (1 - pe))
    assert v["false_pass_rate"] == pytest.approx(fp / (fp + tn))
    assert v["false_fail_rate"] == pytest.approx(fn / (fn + tp))
    assert v["pass_rate_bias"] == pytest.approx(pw - pg)
    e = extra_verdict_metrics(v)
    assert e["balanced_accuracy"] == pytest.approx(1 - (fp / (fp + tn) + fn / (fn + tp)) / 2)
    assert e["mcc"] == pytest.approx(np.corrcoef(gp.astype(float), wp.astype(float))[0, 1])

# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""PPI++ as a measured result (issue #376)."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import ppi_measured as pm  # noqa: E402

from modo_sim.bench.metrics import ppi_mean  # noqa: E402


@pytest.mark.parametrize("n", [2, 3, 4, 5, 10, 21])
def test_vectorised_estimate_is_metrics_ppi_mean_with_cross_fit(n):
    rng = np.random.default_rng(n)
    g = rng.random((5, n))
    w = np.clip(g + rng.normal(0, 0.2, (5, n)), 0, 1)
    wa = rng.random((5, 40))
    got = pm.ppi_cross_fit(g, w, wa.mean(1))
    ref = [ppi_mean(g[i], w[i], wa[i], cross_fit=True)["estimate"] for i in range(5)]
    assert got == pytest.approx(ref)


def test_equivalent_n_and_saving():
    mse = 1.0 / np.arange(1, 41)                     # physics-only error falls as 1/n
    assert pm.equivalent_n(mse, 1.0 / 8) == pytest.approx(8.0)
    assert pm.equivalent_n(mse, (1 / 8 + 1 / 9) / 2) == pytest.approx(8.5)
    assert pm.equivalent_n(mse, 1e-6) == float("inf")
    assert pm.saving(5, 10.0, 40) == pytest.approx(0.5)
    assert pm.saving(5, float("inf"), 40) == pytest.approx(1 - 5 / 40)     # lower bound
    assert pm.saving(10, 8.0, 40) < 0                                       # PPI worse than physics alone


def _pool(noise, seed=0, n=80):
    rng = np.random.default_rng(seed)
    G = np.clip(np.linspace(0.9, 0.1, 8)[:, None] + rng.normal(0, 0.2, (8, n)), 0, 1)
    W = np.clip(G + rng.normal(0, noise, G.shape), 0, 1) if noise is not None else rng.random(G.shape)
    return G, W


def test_a_perfect_model_saves_most_episodes_and_a_useless_one_saves_none():
    rng = np.random.default_rng(0)
    G, W = _pool(0.0)
    perfect = pm.simulate(G, W, 400, rng)["ppi"][5]
    assert pm.saving(5, perfect["equivalent_n"], 40) > 0.8
    G, W = _pool(None)
    useless = pm.simulate(G, W, 400, rng)["ppi"][10]
    assert abs(pm.saving(10, useless["equivalent_n"], 40)) < 0.3


def test_committed_result_has_every_file_and_paired_size():
    res = json.loads((ROOT / "research/results/analysis/ppi_measured.json").read_text())
    assert set(res["files"]) == set(pm.FILES)
    assert res["procedure"]["n_paired"] == list(pm.N_PAIRED)
    for v in res["files"].values():
        assert v["n_start_states"] == 80 and v["estimation_half"] == 40
        for n in map(str, pm.N_PAIRED):
            e = v["n_paired"][n]
            assert e["saving_ci95"][0] <= e["saving_ci95"][1] and -1 <= e["spearman_ppi"] <= 1

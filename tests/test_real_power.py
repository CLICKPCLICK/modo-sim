# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Episodes-per-policy power analysis for the Real Protocol (issue #497), against known analytic cases."""
import re
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import spearmanr

from modo_sim.real import power as pw

DOC = Path(__file__).resolve().parents[1] / "docs" / "benchmark" / "real-protocol.md"


def test_pairwise_matches_the_textbook_formula():
    # 0.4 vs 0.6 at alpha 0.05 (two-sided) and power 0.8, pooled formula without continuity correction: 97 per group
    assert pw.pairwise_n(0.4, 0.6) == 97
    # symmetric in the two rates and in success/failure
    assert pw.pairwise_n(0.6, 0.4) == pw.pairwise_n(0.4, 0.6) == pw.pairwise_n(0.6, 0.4)
    assert pw.pairwise_n(0.1, 0.3) == pw.pairwise_n(0.7, 0.9)
    # by hand: z = 1.959964, 0.841621; pbar = 0.5
    za, zb = 1.959963985, 0.841621234
    n = (za * np.sqrt(2 * 0.25) + zb * np.sqrt(0.24 + 0.24)) ** 2 / 0.2 ** 2     # 96.9
    assert pw.pairwise_n(0.4, 0.6) == int(np.ceil(n))
    with pytest.raises(ValueError):
        pw.pairwise_n(0.5, 0.5)


def test_simulated_power_agrees_with_the_formula():
    for p1, p2 in ((0.4, 0.6), (0.2, 0.5)):
        n = pw.pairwise_n(p1, p2)
        assert abs(pw.pairwise_power_mc(p1, p2, n, draws=40000) - 0.8) < 0.03
        assert pw.pairwise_power_mc(p1, p2, n // 3, draws=20000) < 0.6


def test_chaos_shrinks_differences_by_one_minus_two_c():
    for c in (0.05, 0.1, 0.2):
        a, b = pw.with_chaos(0.3, c), pw.with_chaos(0.7, c)
        assert np.isclose(b - a, 0.4 * (1 - 2 * c))
    assert pw.pairwise_n(0.4, 0.6, chaos=0.1) > pw.pairwise_n(0.4, 0.6, chaos=0.05) > pw.pairwise_n(0.4, 0.6)
    # around 0.5 the observed rates are 0.5 -+ (1 - 2c) d / 2, so chaos c is the same as the difference (1 - 2c) d
    assert pw.pairwise_n(0.4, 0.6, chaos=0.1) == pw.pairwise_n(0.42, 0.58)
    with pytest.raises(ValueError):
        pw.with_chaos(0.5, 0.5)


def test_interval_sizes():
    assert pw.halfwidth_n(0.1) == 97          # 1.96^2 * 0.25 / 0.01 = 96.04
    assert pw.halfwidth_n(0.05) == 385        # 384.15
    assert pw.halfwidth_n(0.1, p=0.9) == 35   # 34.57


def test_detectable_difference_inverts_pairwise_n():
    for n in (20, 50, 97, 200):
        d = pw.detectable_difference(n)
        assert pw.pairwise_n(0.5 - d / 2, 0.5 + d / 2) <= n
        assert pw.pairwise_n(0.5 - 0.98 * d / 2, 0.5 + 0.98 * d / 2) > n
    assert abs(pw.detectable_difference(97) - 0.2) < 0.01
    assert pw.detectable_difference(5, chaos=0.4) is None      # observed rates stay within 0.4-0.6


def test_spearman_rows_matches_scipy_with_ties():
    rng = np.random.default_rng(0)
    true = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    obs = rng.integers(0, 4, (50, 6)) / 4                  # many ties
    got = pw.spearman_rows(obs, true)
    for row, g in zip(obs, got):
        expect = 0.0 if np.all(row == row[0]) else spearmanr(row, true).statistic
        assert np.isclose(g, expect)


def test_ranking_gets_better_with_episodes_and_worse_with_chaos():
    rates = pw.even_rates(10, 0.3, 0.7)
    curve = pw.ranking_curve(rates, [5, 20, 100], draws=1000)
    assert curve[5]["median"] < curve[20]["median"] < curve[100]["median"]
    noisy = pw.ranking_curve(rates, [20], chaos=0.1, draws=1000)
    assert noisy[20]["median"] < curve[20]["median"]
    assert pw.ranking_n(rates, 0.8, "p10") < pw.ranking_n(rates, 0.8, "p10", chaos=0.1) <= 300
    # perfectly separated rates rank perfectly with enough episodes
    assert pw.ranking_curve([0.0, 0.5, 1.0], [400], draws=200)[400]["p10"] == 1.0


def test_table_is_deterministic_and_is_the_one_in_the_doc():
    t = pw.protocol_table()
    assert t == pw.protocol_table()
    md = pw.table_markdown(t)
    doc = DOC.read_text()
    m = re.search(r"<!-- power-table:start -->\n(.*?)\n<!-- power-table:end -->", doc, re.S)
    assert m, "the protocol doc has no generated power table"
    assert m.group(1) == md, "regenerate the table: python benchmarks/power_analysis.py --real-protocol"
    first = t["rows"][1]
    assert first["c0"] == 97                   # 0.40 vs 0.60, the textbook case

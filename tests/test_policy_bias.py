# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Per-policy bias test: paired bootstrap over start states, Holm-adjusted (issue #247)."""
import json
import sys

import numpy as np
import pytest

from modo_sim.bench.metrics import bias_lines, holm, policy_bias


def _rows(biases, n=40, noise=0.08, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for k, b in enumerate(biases):
        g = rng.uniform(0.2, 0.9, n)
        w = np.clip(g + b + rng.normal(0, noise, n), 0, 1)
        rows.append({"policy": f"p{k}", "gt_final_coverage_per_seed": list(g), "wm_final_coverage_per_seed": list(w)})
    return rows


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.9]) == [1.0, 1.0] and holm([]) == []


def test_unbiased_rows_rarely_give_a_significant_policy():
    runs = [policy_bias(_rows([0.0] * 8, seed=s), n_boot=500, seed=s) for s in range(30)]
    any_sig = [bool(r["over_rated"] or r["under_rated"]) for r in runs]
    assert np.mean(any_sig) <= 0.15                     # Holm keeps the family-wise error near alpha 0.05


def test_biased_rows_are_detected_with_their_sign():
    r = policy_bias(_rows([0.0, 0.06, -0.06, 0.0], seed=1))
    assert r["over_rated"] == ["p1"] and r["under_rated"] == ["p2"]
    assert r["policies"]["p1"]["bias"] > 0.04 and r["policies"]["p1"]["ci95"][0] > 0
    assert not r["policies"]["p0"]["significant"]
    assert r == policy_bias(_rows([0.0, 0.06, -0.06, 0.0], seed=1))   # seeded
    text = "\n".join(bias_lines(r))
    assert "p1" in text and "over-rated" in text and "under-rated" in text
    assert policy_bias([{"policy": "x", "gt_final_coverage": 0.5}]) is None
    assert "not available" in bias_lines(None)[0]


def test_opt_in_flag_in_fidelity_cli(tmp_path, monkeypatch, capsys):
    from modo_sim.bench import fidelity as fb

    out, plain = tmp_path / "b.json", tmp_path / "p.json"
    base = ["fidelity", "--world-model", "oracle", "--expert-eps", "0", "0.5", "--no-references", "--seeds", "2",
            "--horizon", "8", "--bootstrap", "0"]
    monkeypatch.setattr(sys, "argv", base + ["--bias", "--out", str(out)])
    fb.main()
    assert "Per-policy bias" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", base + ["--out", str(plain)])
    fb.main()
    with_bias, without = json.loads(out.read_text())["summary"], json.loads(plain.read_text())["summary"]
    assert set(with_bias["bias"]["policies"]) == {"expert_eps0", "expert_eps0.5"}
    assert "bias" not in without                         # off by default: the result is unchanged

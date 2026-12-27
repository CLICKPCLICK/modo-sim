# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Pool difficulty: spread, near ties and a noisy-oracle reference for Spearman (issue #246)."""
import numpy as np
import pytest

from modo_sim.bench.metrics import pool_difficulty, pool_difficulty_of_rows


def _pool(means, n=40, noise=0.1, seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(np.asarray(means)[:, None] + rng.normal(0, noise, (len(means), n)), 0, 1)


def test_separated_pool_is_easy_and_tied_pool_is_hard():
    easy = pool_difficulty(_pool([0.1, 0.3, 0.5, 0.7, 0.9]))
    hard = pool_difficulty(_pool([0.500, 0.502, 0.504, 0.506, 0.508], noise=0.05))
    assert easy["near_tie_share"] == 0.0 and easy["noisy_oracle_spearman"] > 0.95
    assert hard["near_tie_share"] > 0.6 and hard["noisy_oracle_spearman"] < 0.8
    assert easy["true_spread_range"] > hard["true_spread_range"] and easy["true_spread_std"] > hard["true_spread_std"]
    assert easy["n_policies"] == 5 and easy["n_start_states"] == 40


def test_relative_spearman_adjusts_for_difficulty():
    G = _pool([0.50, 0.505, 0.51, 0.515, 0.52])
    perfect = pool_difficulty(G, G.mean(1))
    assert perfect["spearman"] == pytest.approx(1.0)
    assert perfect["spearman_relative_to_noisy_oracle"] == pytest.approx(1.0 / perfect["noisy_oracle_spearman"])
    flat = pool_difficulty(G, np.full(5, 0.4))             # a constant model has no ranking
    assert flat["spearman"] is None and flat["spearman_relative_to_noisy_oracle"] is None
    assert pool_difficulty(G) == pool_difficulty(G)          # seeded
    with pytest.raises(ValueError):
        pool_difficulty(np.zeros(5))


def test_rows_use_the_core_pool_and_need_per_start_state_scores():
    G = _pool([0.2, 0.4, 0.6, 0.8, 0.1, 0.1])
    names = ["a", "b", "c", "d", "random", "hold"]
    rows = [{"policy": p, "gt_final_coverage_per_seed": list(g), "wm_final_coverage": float(g.mean())}
            for p, g in zip(names, G)]
    d = pool_difficulty_of_rows(rows)
    assert d["pool"] == "core" and d["n_policies"] == 4 and d["spearman"] == pytest.approx(1.0)
    assert pool_difficulty_of_rows([{k: v for k, v in r.items() if k != "gt_final_coverage_per_seed"} for r in rows]) is None


def test_benchmark_summary_gains_only_the_new_key():
    from modo_sim.bench import fidelity as fb

    res = fb.run_benchmark("oracle", expert_eps=(0.0, 0.5, 0.75), seeds=2, horizon=10, bootstrap=0)
    s = res["summary"]
    assert "pool_difficulty" in s and s["pool_difficulty"]["n_policies"] == 3
    before = {"world_model", "env_id", "protocol", "n_policies", "seeds", "horizon", "spearman", "pearson",
              "mean_abs_gap", "mmrv", "kendall_tau_b", "pairwise_agreement", "pairwise_agreement_tol0.02",
              "metrics_version", "protocol_version", "core", "command"}
    assert before <= set(s)
    from modo_sim.bench.verify import check

    assert check(res)[0] == "OK"                             # verify still passes with the new key

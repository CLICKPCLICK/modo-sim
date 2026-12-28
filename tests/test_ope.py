# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Importance sampling and doubly robust estimators (issue #468) on a small MDP with known values."""
import itertools
from pathlib import Path

import numpy as np
import pytest

from modo_sim.bench import ope

# A 3-state, 2-action MDP: P[s, a] is the next-state distribution, r[s] the reward on arriving at s.
P = np.array([[[0.8, 0.2, 0.0], [0.1, 0.6, 0.3]],
              [[0.3, 0.7, 0.0], [0.0, 0.2, 0.8]],
              [[0.5, 0.0, 0.5], [0.0, 0.1, 0.9]]])
REW = np.array([0.0, 0.3, 1.0])
B = np.array([[0.5, 0.5], [0.7, 0.3], [0.4, 0.6]])        # behaviour pi_b(a | s)
PI = np.array([[0.2, 0.8], [0.1, 0.9], [0.5, 0.5]])       # target pi(a | s)
GAMMA, T, S0 = 0.9, 3, 0


def truth(pi, horizon):
    """Exact (1 - gamma) * E[sum_{t<horizon} gamma^t r_t] from S0, by dynamic programming."""
    v = np.zeros(3)
    for _ in range(horizon):
        q = (P * (REW[None, None] + GAMMA * v[None, None])).sum(-1)
        v = (pi * q).sum(1)
    return (1 - GAMMA) * v[S0]


def q_infinite(pi):
    """Exact infinite-horizon Q and V of pi on the (1 - gamma) scale."""
    Ppi = np.einsum("sa,sat->st", pi, P)
    V = np.linalg.solve(np.eye(3) - GAMMA * Ppi, (1 - GAMMA) * Ppi @ REW)
    Q = (1 - GAMMA) * (P @ REW) + GAMMA * P @ V
    return Q, V


def trajectories(horizon):
    """Every trajectory from S0 with its probability under the behaviour policy."""
    for acts in itertools.product(range(2), repeat=horizon):
        for nxt in itertools.product(range(3), repeat=horizon):
            s, p, ok = S0, 1.0, True
            states = [S0]
            for a, s2 in zip(acts, nxt):
                p *= B[s, a] * P[s, a, s2]
                if p == 0:
                    ok = False
                    break
                s = s2
                states.append(s)
            if ok:
                yield np.array(states), np.array(acts), p


def _arrays(states, acts):
    R = REW[states[1:]][None]
    W = (PI[states[:-1], acts] / B[states[:-1], acts])[None]
    return R, W


def test_pdis_and_dr_are_exactly_unbiased_by_enumeration():
    Qb = np.random.default_rng(0).uniform(0, 1, (3, 2))      # a wrong value model
    Vb = (PI * Qb).sum(1)
    e_pdis = e_dr = 0.0
    total = 0.0
    for states, acts, p in trajectories(T):
        R, W = _arrays(states, acts)
        e_pdis += p * ope.pdis(R, W, GAMMA)
        Qsa = Qb[states[:-1], acts][None]
        Vn = Vb[states[1:]][None]
        # truncated at T: the last step's bootstrap V(s_T) is left out so the target is the T-step value
        Vn[:, -1] = 0.0
        e_dr += p * ope.dr(R, W, Qsa, Vn, Vb[S0], GAMMA)
        total += p
    assert total == pytest.approx(1.0)
    assert e_pdis == pytest.approx(truth(PI, T), abs=1e-12)
    assert e_dr == pytest.approx(truth(PI, T), abs=1e-12)


def test_dr_with_the_exact_value_model_is_unbiased_for_the_infinite_horizon_value_and_less_noisy():
    Q, V = q_infinite(PI)
    e_dr = 0.0
    for states, acts, p in trajectories(T):       # bootstrap kept: the target is the infinite-horizon value
        R, W = _arrays(states, acts)
        e_dr += p * ope.dr(R, W, Q[states[:-1], acts][None], V[states[1:]][None], V[S0], GAMMA)
    assert e_dr == pytest.approx(V[S0], abs=1e-12)
    rng = np.random.default_rng(1)
    d, i = [], []
    for _ in range(400):
        s, states, acts = S0, [S0], []
        for _ in range(T):
            a = rng.choice(2, p=B[s])
            s = rng.choice(3, p=P[s, a])
            acts.append(a)
            states.append(s)
        states, acts = np.array(states), np.array(acts)
        R, W = _arrays(states, acts)
        d.append(ope.dr(R, W, Q[states[:-1], acts][None], V[states[1:]][None], V[S0], GAMMA))
        i.append(ope.pdis(R, W, GAMMA))
    assert np.std(d) < 0.5 * np.std(i)


def test_wpdis_is_consistent():
    rng = np.random.default_rng(2)
    n, horizon = 20000, 4
    R, W = np.zeros((n, horizon)), np.zeros((n, horizon))
    for i in range(n):
        s = S0
        for t in range(horizon):
            a = rng.choice(2, p=B[s])
            W[i, t] = PI[s, a] / B[s, a]
            s = rng.choice(3, p=P[s, a])
            R[i, t] = REW[s]
    assert ope.wpdis(R, W, GAMMA) == pytest.approx(truth(PI, horizon), abs=0.003)
    assert ope.pdis(R, W, GAMMA) == pytest.approx(truth(PI, horizon), abs=0.005)
    ess = ope.effective_sample_size(W)
    assert ess[0] <= n and np.all(np.diff(ess) <= 1e-9)       # weights spread out step by step


def test_on_policy_weights_reduce_to_the_mean_return():
    rng = np.random.default_rng(3)
    R, W = rng.uniform(0, 1, (7, 5)), np.ones((7, 5))
    want = (1 - GAMMA) * np.mean(R @ GAMMA ** np.arange(5))
    assert ope.pdis(R, W, GAMMA) == pytest.approx(want) and ope.wpdis(R, W, GAMMA) == pytest.approx(want)
    assert ope.wpdis(R, np.zeros_like(W), GAMMA) == 0.0       # no support anywhere: nothing to add


def test_pool_ratios():
    d = np.array([[0.2, -0.3], [0.9, 0.1], [0.0, 0.0]])
    clipped = np.array([False, True, False])
    np.testing.assert_allclose(ope.step_ratios({"kind": "random"}, "random", d, clipped), [1, 1, 1])
    r = ope.step_ratios({"kind": "expert", "eps": 0.5, "det": d}, "random", d, clipped)
    np.testing.assert_allclose(r, [0.5 / 4 * (2 * ope.RANDOM_DELTA_HALF_WIDTH) ** 2, 0, r[0]])
    np.testing.assert_allclose(ope.step_ratios({"kind": "deterministic", "det": d}, "random", d, clipped), 0)
    other = d + np.array([[0, 0], [0.1, 0], [0, 0]])
    np.testing.assert_allclose(ope.step_ratios({"kind": "expert", "eps": 0.25, "det": other}, "deterministic", d),
                               [0.75, 0, 0.75])
    np.testing.assert_allclose(ope.step_ratios({"kind": "deterministic", "det": other}, "deterministic", d), [1, 0, 1])
    np.testing.assert_allclose(ope.step_ratios({"kind": "random"}, "deterministic", d), 0)
    with pytest.raises(ValueError, match="clipped"):
        ope.step_ratios({"kind": "random"}, "random", d)
    with pytest.raises(ValueError, match="kind"):
        ope.step_ratios({"kind": "cem"}, "random", d, clipped)


def test_random_policy_density_matches_the_policy():
    """The random behaviour's delta actions fill a square of the stated half-width, uniformly."""
    from modo_sim.bench.policies import RandomPolicy

    pol = RandomPolicy()
    pol.reset(0)
    s = np.zeros(11)
    pos = np.array([pol([s]) for _ in range(4000)], np.float64)
    deltas = (pos * ope.WORKSPACE_LIMIT - s[:2]) / ope.ACTION_SCALE
    assert np.abs(deltas).max() == pytest.approx(ope.RANDOM_DELTA_HALF_WIDTH, abs=0.01)
    assert not ope.random_clipped(np.zeros((4000, 11)), deltas).any()
    edge = np.zeros((1, 11))
    edge[0, 0] = ope.WORKSPACE_LIMIT - 0.001
    assert ope.random_clipped(edge, np.array([[0.5, 0.0]]))[0]


def test_balance_heuristic_on_disjoint_behaviours():
    """Two behaviours that never share a trajectory, a target covered by one of them: unbiased over the mixture."""
    W = np.array([[1.0, 1.0], [0.0, 0.0]])        # episode 0 from the covering behaviour, episode 1 from the other
    R = np.array([[1.0, 1.0], [0.5, 0.5]])
    got = ope.pdis(np.concatenate([R[:1]]), ope.group_weights(W[:1], 0.5), GAMMA)
    assert got == pytest.approx(2 * (1 - GAMMA) * (1 + GAMMA))
    mix = ope.pdis(R, np.concatenate([ope.group_weights(W[:1], 0.5), ope.group_weights(W[1:], 0.5)]), GAMMA)
    assert mix == pytest.approx((1 - GAMMA) * (1 + GAMMA))    # the covering behaviour's mean return
    with pytest.raises(ValueError):
        ope.group_weights(W, 0.0)


def test_bad_inputs_are_refused():
    with pytest.raises(ValueError, match="shape"):
        ope.pdis(np.zeros((2, 3)), np.zeros((2, 2)), 0.9)
    with pytest.raises(ValueError, match="gamma"):
        ope.pdis(np.zeros((2, 3)), np.zeros((2, 3)), 1.0)
    with pytest.raises(ValueError, match="non-negative"):
        ope.wpdis(np.zeros((1, 2)), -np.ones((1, 2)), 0.9)
    with pytest.raises(ValueError, match="shaped like"):
        ope.dr(np.zeros((1, 2)), np.ones((1, 2)), np.zeros((1, 3)), np.zeros((1, 2)), 0.0, 0.9)


def test_script_helpers():
    from benchmarks import ope_baselines as ob

    assert ob.target_of("random")["kind"] == "random"
    assert ob.target_of("expert_eps0.25") == {"kind": "expert", "eps": 0.25, "qualifies": True}
    assert not ob.target_of("dp_pusht_state_step10000")["qualifies"]
    with pytest.raises(ValueError):
        ob.target_of("cem")
    nxt = np.arange(10, dtype=float).reshape(5, 2)     # two episodes of 3 and 2 steps: next-state actions
    first = np.array([[-1.0, -1.0], [-2.0, -2.0]])
    got = ob.actions_at_logged_states(nxt, first, [3, 2])
    np.testing.assert_array_equal(got[0], [[-1, -1], [0, 1], [2, 3]])
    np.testing.assert_array_equal(got[1], [[-2, -2], [6, 7]])


def test_script_end_to_end_on_a_tiny_pool(tmp_path, monkeypatch):
    """Real logged data and FQE fits on a pool without Diffusion Policy checkpoints (nothing downloaded)."""
    import json

    from benchmarks import fqe_baseline as fb
    from benchmarks import ope_baselines as ob

    monkeypatch.setattr(fb, "DP_STEPS", ())
    pool = ["expert_eps0", "expert_eps0.5", "random", "hold"]
    monkeypatch.setattr(fb, "POOL", pool)
    out, prefix = tmp_path / "ope.json", tmp_path / "scores" / "ope"
    assert ob.main(["--random-episodes", "2", "--expert-episodes", "1", "--horizon", "4", "--seeds", "2",
                    "--iters", "1", "--steps", "1", "--batch", "4", "--noise-samples", "2", "--fqe-seeds", "2",
                    "--cache", str(tmp_path / "cache"), "--out", str(out), "--scores-prefix", str(prefix)]) == 0
    rep = json.loads(out.read_text())
    by = {p["policy"]: p for p in rep["policies"]}
    # random is fully covered by the random behaviour: on-policy weights 1 / (2/3) on the random episodes
    assert by["random"]["supported_episodes_at_step"]["0"] == 2
    assert by["random"]["pdis"] == pytest.approx(by["random"]["wpdis"], rel=0.5)
    assert all(np.isfinite(p["dr"]).all() and len(p["dr"]) == 2 for p in rep["policies"])
    for key in ("pdis", "wpdis", "dr"):
        d = json.loads(Path(f"{prefix}_{key}.json").read_text())
        assert d["kind"] == "baseline_scores" and set(d["replicates"][0]) == set(pool)
        assert len(d["replicates"]) == (2 if key == "dr" else 1)
    assert not Path(str(out) + ".partial.sqlite3").exists()

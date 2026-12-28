# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Active evaluation (issue #469) on synthetic outcomes where the answer is known."""
from pathlib import Path
import sys

import numpy as np
import pytest

from modo_sim.bench import active_eval as ae

ROOT = Path(__file__).resolve().parents[1]
P, N, INFORMATIVE = 4, 40, np.arange(4)


def _world():
    """Policies differ only on 4 start states, and there the model has their order backwards."""
    G = np.full((P, N), 0.5)
    W = np.full((P, N), 0.5)
    for s in INFORMATIVE:
        G[:, s] = np.arange(P) / 3
        W[:, s] = (P - 1 - np.arange(P)) / 3
    return G, W


def test_model_alone_is_wrong_and_the_estimate_is_exact_with_every_start_state():
    G, W = _world()
    c = ae.curve(G, [W], "random", N)
    assert c[0] == pytest.approx(-1.0)                 # the model alone ranks backwards
    assert c[-1] == pytest.approx(1.0)                 # with every start state run, physics decides


def test_disagreement_finds_the_informative_start_states_first():
    G, W = _world()
    seq = ae.order("disagreement", [W], np.arange(N), np.random.default_rng(0))
    assert set(seq[:4]) == set(INFORMATIVE)
    assert ae.curve(G, [W], "disagreement", 1)[1] == pytest.approx(1.0)   # one start state is enough
    rand = [ae.curve(G, [W], "random", 1, seed=s)[1] for s in range(50)]
    assert np.mean(rand) < 0                              # random mostly picks an uninformative one


def test_uncertainty_follows_ensemble_disagreement():
    G, W = _world()
    other = W.copy()
    other[:, INFORMATIVE] = G[:, INFORMATIVE]            # a second member that disagrees only there
    seq = ae.order("uncertainty", [W, other], np.arange(N), np.random.default_rng(0))
    assert set(seq[:4]) == set(INFORMATIVE)
    with pytest.raises(ValueError, match="ensemble"):
        ae.order("uncertainty", [W], np.arange(N), np.random.default_rng(0))


def test_study_reports_intervals_and_paired_differences():
    G, W = _world()
    res = ae.study(G, [W], budget=3, repeats=30, fraction=0.5, rules=("random", "disagreement"), seed=1)
    d = res["rules"]["disagreement"]
    assert len(d["mean"]) == 4 and all(lo <= m <= hi for lo, m, hi in zip(d["lo"], d["mean"], d["hi"]))
    assert d["minus_random"]["mean"][1] > 0               # better than random after one start state
    assert "curves" not in d and res["candidates_per_repeat"] == 20


def test_bad_inputs():
    G, W = _world()
    with pytest.raises(ValueError, match="budget"):
        ae.curve(G, [W], "random", 0)
    with pytest.raises(ValueError, match="unknown rule"):
        ae.order("greedy", [W], np.arange(N), np.random.default_rng(0))
    with pytest.raises(ValueError, match="policies, start states"):
        ae.curve(G, [W[:, :5]], "random", 2)


def test_script_on_committed_results():
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import active_evaluation as av

    res = av.run(budget=5, repeats=10)
    assert set(res["rules"]) == set(ae.RULES) and res["ensemble"] == 3 and len(res["rules"]["random"]["mean"]) == 6
    assert "| disagreement minus random |" in av.table(res)
    assert av.main(["--check"]) == 0

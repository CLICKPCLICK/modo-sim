# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Error agreement between world models (issue #369)."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import error_agreement as ea  # noqa: E402

NAMES = ["a", "b", "c", "d", "e", "f"]


def _world(seed=0, n=40):
    rng = np.random.default_rng(seed)
    G = np.clip(np.linspace(0.9, 0.1, 6)[:, None] + rng.normal(0, 0.1, (6, n)), 0, 1)
    bias = np.array([-0.2, 0.1, 0.0, 0.15, -0.1, 0.05])[:, None]
    shared = rng.normal(0, 0.05, (6, n))
    Wa = G + bias + shared + rng.normal(0, 0.02, (6, n))
    Wb = G + bias + shared + rng.normal(0, 0.02, (6, n))          # the same mistakes as a
    Wc = G - bias + rng.normal(0, 0.05, (6, n))                   # the opposite mistakes
    return G, Wa, Wb, Wc


def test_shared_mistakes_correlate_and_opposite_ones_do_not():
    G, Wa, Wb, Wc = _world()
    same = ea.compare(G, Wa, Wb, resamples=200)
    opp = ea.compare(G, Wa, Wc, resamples=200)
    assert same["per_policy"]["value"] > 0.9 and same["per_policy"]["lo"] > 0.5
    assert same["per_episode"]["value"] > 0.8
    assert opp["per_policy"]["value"] < -0.9
    assert same["per_policy"]["lo"] <= same["per_policy"]["value"] <= same["per_policy"]["hi"]


def test_swapped_pairs_and_jaccard():
    g = np.array([0.9, 0.5, 0.1])
    assert ea.swapped(g, np.array([0.4, 0.6, 0.1])) == {(0, 1)}
    assert ea.swapped(g, np.array([0.9, 0.5, 0.1])) == set()
    assert ea.swapped(np.array([0.50, 0.49, 0.1]), np.array([0.4, 0.6, 0.1])) == set()     # a tie in physics
    assert ea._jaccard({(0, 1)}, {(0, 1), (1, 2)}) == pytest.approx(0.5) and np.isnan(ea._jaccard(set(), set()))


def test_files_must_hold_the_same_episodes():
    G, Wa, Wb, _ = _world()
    ok = ea.aligned({"x": (NAMES, G, Wa), "y": (NAMES[::-1], G[::-1], Wb[::-1])})          # order does not matter
    assert ok[0] == sorted(NAMES) and np.array_equal(ok[2]["y"], Wb)
    with pytest.raises(ValueError, match="physics scores differ"):
        ea.aligned({"x": (NAMES, G, Wa), "y": (NAMES, G + 0.01, Wb)})
    with pytest.raises(ValueError, match="other policies"):
        ea.aligned({"x": (NAMES, G, Wa), "y": (NAMES[:-1] + ["z"], G, Wb)})


def test_groups():
    assert ea.group_of("mix20_s0", "mix20_s1") == "same data, different seeds"
    assert ea.group_of("random_s0", "kit") == "same data, different model size"
    assert ea.group_of("mix20_s0", "kit") == "different training data"
    assert ea.group_of("oracle_fd", "kit") == "against the finite-difference oracle"


def test_committed_analysis_covers_every_pair_of_the_mixed_v1_models():
    res = json.loads((ROOT / "research/results/analysis/error_agreement.json").read_text())
    k = len(ea.DEFAULT_MODELS)
    assert res["files"] == ea.DEFAULT_MODELS and len(res["pairs"]) == k * (k - 1) // 2
    assert res["n_start_states"] == 80 and len(res["policies"]) == 10
    assert sum(g["n_pairs"] for g in res["groups"].values()) == len(res["pairs"])
    small = ea.analyse({k: ea.DEFAULT_MODELS[k] for k in ("mix20_s0", "mix20_s1")}, resamples=20)
    assert small["pairs"]["mix20_s0 vs mix20_s1"]["per_policy"]["value"] == pytest.approx(
        res["pairs"]["mix20_s0 vs mix20_s1"]["per_policy"]["value"])           # point values do not depend on resamples

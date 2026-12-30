# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Meta-evaluator (issue #471) on synthetic signals, with the leakage check."""
from pathlib import Path
import sys

import numpy as np
import pytest

from modo_sim.bench import meta_eval as me

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["a", "b", "c", "d", "e", "random", "hold"]


def _truth():
    return np.array([0.9, 0.7, 0.6, 0.4, 0.3, 0.05, 0.02])


def test_rank_average():
    s = {"x": np.array([3.0, 2, 1]), "y": np.array([1.0, 2, 3]), "z": np.array([3.0, 2, 1])}
    np.testing.assert_allclose(me.rank_average(s), [(2 + 0 + 2) / 3, 1, (0 + 2 + 0) / 3])   # 0-based ranks


def test_stacker_never_uses_the_held_out_policys_own_truth():
    rng = np.random.default_rng(0)
    t = _truth()
    sig = {"s1": t + rng.normal(0, 0.05, 7), "s2": rng.normal(size=7)}
    base = me.lopo_stacker(sig, t)
    for i in range(7):
        moved = t.copy()
        moved[i] += 5.0                                   # a wildly different own outcome
        got = me.lopo_stacker(sig, moved)
        assert got[i] == pytest.approx(base[i])          # its own prediction is unchanged
        assert not np.allclose(np.delete(got, i), np.delete(base, i))   # the others' fits do use it


def test_stacker_recovers_a_linear_combination():
    rng = np.random.default_rng(1)
    s1, s2 = rng.normal(size=12), rng.normal(size=12)
    t = 2 * s1 - s2 + 0.3
    pred = me.lopo_stacker({"s1": s1, "s2": s2}, t, alpha=1e-6)
    np.testing.assert_allclose(pred, t, atol=1e-4)


def test_compare_scores_every_signal_and_both_combinations():
    t = _truth()
    sig = {"perfect": t.copy(), "reversed": -t, "noise": np.array([0.1, 0.5, 0.2, 0.9, 0.3, 0.8, 0.4])}
    out = me.compare(sig, t, NAMES)
    assert out["signals"]["perfect"]["spearman"] == pytest.approx(1.0)
    assert out["signals"]["reversed"]["spearman"] == pytest.approx(-1.0)
    assert out["signals"]["perfect"]["mmrv"] == pytest.approx(0.0)
    assert out["signals"]["perfect"]["core_spearman"] == pytest.approx(1.0)   # random and hold left out
    assert set(out) == {"signals", "rank_average", "stacker"}
    assert "stacker" not in me.compare({"perfect": t}, t, NAMES)              # one signal: nothing to combine


def test_bad_inputs():
    with pytest.raises(ValueError, match="one finite value"):
        me.rank_average({"x": np.array([1.0, np.nan, 2.0])})
    with pytest.raises(ValueError, match="three policies"):
        me.lopo_stacker({"x": np.array([1.0, 2.0])}, np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="alpha"):
        me.lopo_stacker({"x": np.arange(4.0)}, np.arange(4.0), alpha=0)


def test_script_on_committed_results():
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import meta_evaluator as mv

    res = mv.run(resamples=20)
    kinds = [r["kind"] for r in res["rows"]]
    assert kinds[0] == "world model" and kinds.count("combination") == 2
    assert all(r["ci95"]["spearman"] is not None for r in res["rows"])
    assert "| ridge stacker, leave one policy out | combination |" in mv.table(res)
    assert mv.main(["--check"]) == 0                     # the committed JSON and table are up to date

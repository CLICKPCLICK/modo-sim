# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Difficulty dial (issue #437): deterministic, disjoint levels of dev start states, and runs on a level."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

from modo_sim import cli
from modo_sim.bench.difficulty import LEVELS, difficulty_seeds, difficulty_table
from modo_sim.bench.splits import TEST_FIRST_SEED, TEST_LAST_SEED

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import difficulty_subsets as ds  # noqa: E402


def test_levels_are_disjoint_complete_and_far_from_the_locked_test_seeds():
    levels = [set(difficulty_seeds(lvl)) for lvl in LEVELS]
    assert not (levels[0] & levels[1] or levels[0] & levels[2] or levels[1] & levels[2])
    allseeds = set().union(*levels)
    assert allseeds == set(range(200000, 200080))
    assert all(not (TEST_FIRST_SEED <= s <= TEST_LAST_SEED) for s in allseeds)
    assert {len(x) for x in levels} <= {26, 27}


def test_shipped_levels_are_current_and_deterministic():
    assert ds.main(["--check"]) == 0
    assert ds.run() == ds.run()


def test_split_puts_clearly_separated_start_states_in_easy():
    # Start state 0 separates the policies cleanly; 2 is all near-ties; 1 is in between.
    G = np.array([[0.1, 0.10, 0.50], [0.5, 0.11, 0.50], [0.9, 0.5, 0.51]])
    levels = ds.split([10, 11, 12], ds.start_state_features(G))
    assert levels == {"easy": [10], "medium": [11], "hard": [12]}


def test_harder_levels_have_more_near_ties():
    s = difficulty_table()["summary"]
    assert s["easy"]["mean_near_ties"] < s["medium"]["mean_near_ties"] < s["hard"]["mean_near_ties"]


def test_unknown_level_and_wrong_track_are_refused(capsys):
    with pytest.raises(ValueError):
        difficulty_seeds("extreme")
    with pytest.raises(SystemExit):
        cli.main(["--world-model", "oracle", "--track", "quick", "--difficulty", "easy", "--dry-run"])
    assert "mixed track only" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(["--world-model", "oracle", "--track", "mixed", "--difficulty", "easy", "--seeds", "3", "--dry-run"])


def test_seed_list_runs_exactly_those_start_states():
    from modo_sim.bench.fidelity import run_benchmark

    kw = dict(expert_eps=(0.0,), references=True, horizon=15, bootstrap=0, verbose=False)
    picked = run_benchmark("oracle", seed_list=[200005, 200002], **kw)
    one = run_benchmark("oracle", first_seed=200005, seeds=1, **kw)
    assert picked["summary"]["seed_list"] == [200002, 200005] and picked["summary"]["seeds"] == 2
    a = {r["policy"]: r["gt_final_coverage_per_seed"] for r in picked["policies"]}
    b = {r["policy"]: r["gt_final_coverage_per_seed"] for r in one["policies"]}
    assert all(a[k][1] == b[k][0] for k in a)
    with pytest.raises(ValueError):
        run_benchmark("oracle", seed_list=[200001, 200001], **kw)


def test_difficulty_result_tables_match_the_result_files():
    """Every per-level table on docs/benchmark/difficulty.md comes from the result files, with 95% intervals."""
    import difficulty_results as dr

    assert dr.main(["--check"]) == 0
    t = dr.table(dr.MODELS["big-mix20-s0"])
    assert "Spearman [95% CI]" in t and "| hard | 26 | 0.867 [0.68, 0.95] |" in t

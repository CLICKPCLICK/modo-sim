# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Laptop mode analysis (issue #483): subset choice, agreement, and the committed outputs are current."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import laptop_mode as lm  # noqa: E402


def _model(gt: dict, wm: dict) -> dict:
    return {"file": "x", "gt": {k: np.asarray(v, float) for k, v in gt.items()},
            "wm": {k: np.asarray(v, float) for k, v in wm.items()}}


def test_policies_are_spread_over_the_oracle_order():
    oracle = _model({f"p{i}": [i / 10] * 3 for i in range(10)}, {f"p{i}": [0] * 3 for i in range(10)})
    assert lm.choose_policies(oracle, 4) == ["p0", "p3", "p6", "p9"]
    assert lm.choose_policies(oracle, 10) == sorted(oracle["gt"])


def test_model_score_uses_the_first_start_states_only():
    m = _model({"a": [0.1, 0.9], "b": [0.5, 0.5], "c": [0.9, 0.1]}, {"a": [0.1, 0.0], "b": [0.5, 0.0], "c": [0.9, 0.0]})
    assert lm.model_score(m, ["a", "b", "c"], 1) == 1.0


def test_agreement_of_identical_and_reversed_scores():
    full = np.array([0.9, 0.8, 0.7])
    same = lm.agreement(full, full)
    assert same["spearman"] == 1.0 and same["best_model_kept"] and same["max_score_change"] == 0
    rev = lm.agreement(full, full[::-1].copy())
    assert rev["spearman"] == -1.0 and not rev["best_model_kept"]


def test_committed_outputs_are_current():
    assert lm.main(["--check"]) == 0


def test_clear_pairs_kept():
    full = np.array([0.9, 0.8, 0.79, 0.5])
    quick = np.array([0.85, 0.7, 0.75, 0.6])   # the two close models swap; the clear pairs keep their order
    n, kept = lm.clear_pairs_kept(full, quick, 0.05)
    assert n == 5 and kept == 1.0
    assert lm.clear_pairs_kept(full, quick, 1.0) == (0, None)

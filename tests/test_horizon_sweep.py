# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Horizon sweep (issue #139)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import horizon_sweep as hs  # noqa: E402


def test_oracle_at_two_horizons_on_one_start_state(tmp_path):
    out = tmp_path / "sweep.json"
    assert hs.main(["--world-model", "oracle-true-velocity", "--horizons", "10", "20", "--seeds", "1",
                    "--gt-cache", str(tmp_path / "gt"), "--out", str(out)]) == 0
    r = json.loads(out.read_text())
    assert [h["horizon"] for h in r["horizons"]] == [10, 20]
    assert r["policies"] == ["random", "hold"] and r["first_seed"] == 200000
    for h in r["horizons"]:
        assert h["mean_abs_gap"] == pytest.approx(0.0, abs=1e-9)   # true-velocity oracle repeats physics exactly
        assert set(h) >= {"spearman", "core_spearman", "mmrv", "kappa"}
    assert len(list((tmp_path / "gt").glob("*.npz"))) == 4          # one cache entry per policy and horizon


def test_locked_test_start_states_are_refused():
    with pytest.raises(ValueError, match="locked test range"):
        hs.sweep("oracle", [10], seeds=1, first_seed=900000)
    with pytest.raises(ValueError):
        hs.sweep("oracle", [10], seeds=10, first_seed=899995)

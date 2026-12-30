# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Pool diversity metrics (issue #442)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

from modo_sim.bench.pool_diversity import WARN_SINGLE_FAMILY, behaviour_distance, policy_family, pool_diversity

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import pool_diversity_report as rep  # noqa: E402


def _rows(spec: dict[str, list[float]]) -> list[dict]:
    return [{"policy": k, "gt_final_coverage_per_seed": v} for k, v in spec.items()]


def test_families_from_names():
    assert policy_family("dp_pusht_state_step10000") == "Diffusion Policy"
    assert policy_family("expert_eps0.25") == "scripted planner"
    assert policy_family("hold") == "reference" and policy_family("mystery") == "other"


def test_behaviour_distance_is_mean_absolute_difference():
    D = behaviour_distance([[0.0, 1.0], [0.5, 0.5], [0.0, 1.0]])
    assert D[0, 1] == pytest.approx(0.5) and D[0, 2] == 0 and np.allclose(D, D.T)


def test_good_pool_has_no_warnings_and_weak_pool_is_flagged():
    good = pool_diversity(_rows({"dp_a": [0.9, 0.8], "expert_eps0": [0.5, 0.6], "expert_eps0.5": [0.2, 0.1],
                                 "random": [0.0, 0.0], "hold": [0.0, 0.01]}), n_boot=50)
    assert good["warnings"] == [] and good["n_families"] == 2
    assert good["behaviour_distance"]["closest_pair"] == ["dp_a", "expert_eps0"]   # random/hold left out
    weak = pool_diversity(_rows({"dp_a": [0.50, 0.51], "dp_b": [0.505, 0.51], "dp_c": [0.6, 0.6]}), n_boot=50)
    assert WARN_SINGLE_FAMILY in weak["warnings"]
    assert any("behave almost alike" in w for w in weak["warnings"])
    assert any("span only" in w for w in weak["warnings"])


def test_needs_two_non_reference_policies():
    with pytest.raises(ValueError):
        pool_diversity(_rows({"dp_a": [0.5], "random": [0.0], "hold": [0.0]}))


def test_committed_report_is_current():
    assert rep.main(["--check"]) == 0

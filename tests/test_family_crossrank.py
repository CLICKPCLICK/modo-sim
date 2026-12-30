# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Policy-family held-out evaluation across result sets (#377)."""

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

import family_crossrank as fh  # noqa: E402


def test_family_names():
    assert fh.family("dp_pusht_state_step10000") == "Diffusion Policy"
    assert fh.family("ppo_pusht_100000") == "PPO"
    assert fh.family("random") is None
    with pytest.raises(ValueError):
        fh.family("mystery")


def test_scores_on_a_fixture():
    def pol(name, g, w):
        return {"policy": name, "gt_final_coverage_per_seed": g, "wm_final_coverage_per_seed": w}

    doc = {"policies": [pol("bc_a", [0.2, 0.3], [0.2, 0.3]), pol("bc_b", [0.6, 0.7], [0.6, 0.7]),
                        pol("expert_eps0", [0.99, 0.98], [0.40, 0.50]), pol("expert_eps0.5", [0.5, 0.4], [0.9, 0.9]),
                        pol("random", [0.0, 0.0], [0.0, 0.0])]}
    s = fh.family_scores(doc)
    bc = s["behaviour cloning"]
    # pairs (bc, planner) with differing physics: a<eps0 ok? wm 0.25<0.45 yes; a<eps0.5 yes; b<eps0 wm .65>.45 no;
    # b>eps0.5 physics .65>.45 but wm .65<.9 no -> 2 of 4
    assert np.isclose(bc["cross_pair_agreement"], 0.5)


def test_committed_outputs_up_to_date():
    assert fh.main(["--check"]) == 0

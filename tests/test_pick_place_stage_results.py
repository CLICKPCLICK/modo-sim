# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Stored evidence for the pick-and-place failure stages (issue #58)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "research" / "results"


def test_state_stages_match_mujoco_on_ten_scripted_expert_episodes():
    rows = json.loads((ROOT / "analysis" / "pick_place_stage_check.json").read_text())["expert_eps0"]
    assert len(rows) == 10
    for r in rows:
        assert r["success"] and r["furthest_stage"] == "release"
        assert abs(r["state_grasp_step"] - r["contact_grasp_step"]) <= 1      # grasp: same step, or one step apart
        assert r["state_place_step"] == r["env_placed_step"]                   # place: the env's own test
        assert r["state_release_step"] == r["env_success_step"]               # release: the success step
        names = [s for _, s in r["timeline"]]
        assert names == ["none", "reach", "grasp", "lift", "carry", "place", "release"]


def test_oracle_result_has_a_stage_confusion_table_on_the_diagonal():
    s = json.loads((ROOT / "pick_place" / "fidelity_pp_oracle_v1_80seeds_stages.json").read_text())["summary"]
    c = s["stage_confusion"]
    assert c["stages"] == ["none", "reach", "grasp", "lift", "carry", "place", "release"]
    assert c["all"]["n"] == s["n_policies"] * s["seeds"]
    assert c["all"]["agreement"] == 1.0 and c["all"]["imagined_further"] == c["all"]["imagined_shorter"] == 0

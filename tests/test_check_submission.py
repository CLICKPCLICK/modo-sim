# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Leaderboard submission check: a correct mixed-track file passes; each broken rule is reported."""

import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location("check_submission", Path(__file__).parents[1] / "scripts/check_submission.py")
cs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cs)


def _file(tmp_path, **over):
    names = sorted(cs.track_policies("mixed"))
    rows = [{"policy": n, "gt_final_coverage": 0.5, "wm_final_coverage": 0.4,
             "gt_final_coverage_per_seed": [0.5] * 30, "wm_final_coverage_per_seed": [0.4] * 30} for n in names]
    s = {"seeds": 30, "env_id": "ModoPushT-v0", "protocol_version": "1.0", "horizon": 150, "first_seed": 200000,
         "mujoco_version": "4.2.0", "world_model": "my_wm", "spearman": 0.9, "mmrv": 0.02}
    s.update(over)
    p = tmp_path / "sub.json"
    p.write_text(json.dumps({"summary": s, "policies": rows}))
    return p


def test_correct_submission_passes(tmp_path):
    errs, row = cs.check(_file(tmp_path))
    assert errs == [] and row["track"] == "mixed"


def test_each_rule_is_enforced(tmp_path):
    for over, word in [({"protocol_version": "v0.2"}, "Protocol 1.0"), ({"seeds": 20}, "30 start states"),
                       ({"first_seed": 900000}, "dev start states"), ({"mujoco_version": "3.17.0"}, "MuJoCo 4.2.0"),
                       ({"world_model": "oracle_physics"}, "reference"), ({"horizon": 300}, "horizon")]:
        errs, _ = cs.check(_file(tmp_path, **over))
        assert any(word in e for e in errs), (over, errs)

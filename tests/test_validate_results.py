# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The committed result files pass the validator, and the validator catches broken files."""

import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location("validate_results", Path(__file__).parents[1] / "scripts/validate_results.py")
vr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vr)


def test_committed_results_are_valid():
    assert vr.validate() == []


def test_broken_files_are_caught(tmp_path):
    good = {"summary": {"seeds": 2, "spearman": 0.5},
            "policies": [{"policy": "a", "gt_final_coverage": 0.5, "wm_final_coverage": 0.4,
                          "gt_final_coverage_per_seed": [0.4, 0.6], "wm_final_coverage_per_seed": [0.3, 0.5]}]}
    bad = json.loads(json.dumps(good))
    bad["policies"][0]["wm_final_coverage_per_seed"] = [0.3]           # wrong length
    bad["summary"]["spearman"] = 1.7                                    # impossible correlation
    (tmp_path / "t").mkdir()
    (tmp_path / "t/good.json").write_text(json.dumps(good))
    (tmp_path / "t/bad.json").write_text(json.dumps(bad))
    (tmp_path / "t/new.json").write_text(json.dumps(good))
    (tmp_path / "registry.json").write_text(json.dumps({"files": [{"path": "t/good.json"}, {"path": "t/bad.json"},
                                                                 {"path": "t/gone.json"}]}))
    problems = "\n".join(vr.validate(tmp_path))
    assert "t/good.json" not in problems
    assert "t/bad.json: a: per-start-state lists" in problems and "summary.spearman = 1.7" in problems
    assert "t/new.json: not in registry.json" in problems and "missing file: t/gone.json" in problems

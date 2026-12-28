# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Rank aggregation across tasks (issue #440) with a stub loader."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import task_aggregation as ta  # noqa: E402

POL = ["a", "b", "c", "d", "e"]
GT = [0.9, 0.7, 0.5, 0.3, 0.1]
FILES = {"ref1": GT, "good1": [0.8, 0.85, 0.4, 0.35, 0.1], "bad1": [0.1, 0.3, 0.5, 0.7, 0.9],
         "ref2": GT, "good2": GT, "bad2": [0.9, 0.3, 0.5, 0.7, 0.1]}


def _stub(spec):
    return [{"policy": p, "gt": g, "wm": w} for p, g, w in zip(POL, GT, FILES[spec])]


def _write(tmp_path, methods=None):
    tables = {"tables": {"t1": {"rows": [{"label": "R", "files": ["ref1"]}, {"label": "G", "files": ["good1"]},
                                         {"label": "B", "files": ["bad1"]}]},
                         "t2": {"rows": [{"label": "R", "files": ["ref2"]}, {"label": "G", "files": ["good2"]},
                                         {"label": "B", "files": ["bad2"]}]}}}
    cfg = {"reference": "ref", "tasks": {"one": "t1", "two": "t2"},
           "methods": methods or {"ref": {"one": "R", "two": "R"}, "good": {"one": "G", "two": "G"},
                                  "bad": {"one": "B", "two": "B"}}}
    (tmp_path / "t.json").write_text(json.dumps(tables))
    (tmp_path / "c.json").write_text(json.dumps(cfg))
    return tmp_path / "c.json", tmp_path / "t.json"


def test_aggregates_by_hand(tmp_path):
    c, t = _write(tmp_path)
    res = ta.run(resamples=50, config=c, tables=t, load_scores=_stub)
    by = {r["method"]: r for r in res["rows"]}
    assert by["ref"]["normalised_mean"] == 1.0
    assert by["bad"]["per_task"]["one"]["spearman"] == pytest.approx(-1.0)
    assert by["good"]["per_task"]["two"]["spearman"] == pytest.approx(1.0)
    # good: Spearman 0.9 on task one and 1.0 on task two, normalised by the reference's 1.0
    assert by["good"]["normalised_mean"] == pytest.approx(0.95)
    assert by["ref"]["mean_rank"] == pytest.approx(1.25) and by["good"]["mean_rank"] == pytest.approx(1.75)
    assert [r["method"] for r in res["rows"]] == ["ref", "good", "bad"]
    lo, hi = by["good"]["normalised_mean_ci95"]
    assert lo <= by["good"]["normalised_mean"] <= hi
    assert "| good |" in ta.table(res)


def test_bad_configs(tmp_path):
    c, t = _write(tmp_path, methods={"ref": {"one": "R"}})
    with pytest.raises(ValueError, match="no row for task"):
        ta.run(resamples=5, config=c, tables=t, load_scores=_stub)
    c, t = _write(tmp_path, methods={"ref": {"one": "R", "two": "X"}})
    with pytest.raises(ValueError, match="no row 'X'"):
        ta.run(resamples=5, config=c, tables=t, load_scores=_stub)
    c, t = _write(tmp_path, methods={"good": {"one": "G", "two": "G"}})
    with pytest.raises(ValueError, match="reference"):
        ta.run(resamples=5, config=c, tables=t, load_scores=_stub)


def test_committed_outputs_are_up_to_date():
    assert ta.main(["--check"]) == 0
    res = ta.run(resamples=10)
    assert set(res["tasks"]) == {"Push-T", "Push-L", "Push-T with posts"}
    assert all(len(r["per_task"]) == 3 for r in res["rows"]) and np.isfinite(res["rows"][0]["mean_rank"])

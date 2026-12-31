# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""benchmarks/plot_policy_scores.py writes a PNG headless and sorts policies by true score (issue #175)."""

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")                       # not installed on every CI runner
sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
import plot_policy_scores as pps  # noqa: E402

RESULT = {"summary": {"world_model": "wm", "spearman": 0.5},
          "policies": [{"policy": "hold", "gt_final_coverage": 0.1, "wm_final_coverage": [0.2, 0.2]},
                       {"policy": "expert", "gt_final_coverage": [0.9, 1.0], "wm_final_coverage": 0.7}]}


def test_sorted_by_true_score():
    rows = pps.policy_scores(RESULT)
    assert [r[0] for r in rows] == ["expert", "hold"]
    assert rows[0][1] == pytest.approx(0.95) and rows[1][2] == pytest.approx(0.2)


def test_writes_png(tmp_path):
    f = tmp_path / "r.json"
    f.write_text(json.dumps(RESULT))
    out = tmp_path / "fig.png"
    pps.main([str(f), "--out", str(out)])
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_real_protocol_file(tmp_path):
    f = next(Path(__file__).parents[1].glob("research/results/push_t/*run79d.json"))
    out = pps.plot(json.loads(f.read_text()), tmp_path / "a.png")
    assert out.stat().st_size > 1000


def test_missing_scores_raise():
    with pytest.raises(ValueError):
        pps.policy_scores({"policies": [{"policy": "x"}]})

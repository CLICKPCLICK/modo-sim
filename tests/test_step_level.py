# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Step-level evaluation (issue #473): per-step coverage error and steps to success."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from modo_sim.bench import fidelity as fb
from modo_sim.bench.verdicts import step_level

ROOT = Path(__file__).resolve().parents[1]


def _row(name, err, g, w):
    return {"policy": name, "step_coverage_abs_error_per_seed": err, "gt_steps_to_success_per_seed": g,
            "wm_steps_to_success_per_seed": w}


def test_step_level_by_hand():
    rows = [_row("a", [0.1, 0.3], [20.0, 151.0], [25.0, 151.0]),
            _row("b", [0.2, 0.2], [60.0, 90.0], [151.0, 80.0])]
    s = step_level(rows)
    assert s["step_coverage_abs_error"] == pytest.approx(0.2)
    assert s["per_policy"] == {"a": pytest.approx(0.2), "b": pytest.approx(0.2)}
    t = s["steps_to_success"]
    assert t["episodes"] == 4 and t["both_succeed"] == 2               # (20, 25) and (90, 80)
    assert t["mean_abs_gap_when_both_succeed"] == pytest.approx(7.5)
    # ranks g: 1 4 2 3, w: 1 3.5 3.5 2 -> 3 / sqrt(5 * 4.5)
    assert t["spearman_episodes"] == pytest.approx(3 / np.sqrt(22.5))
    # mean steps a: 85.5 (physics) vs 88 (model), b: 75 vs 115.5 -> opposite orders
    assert t["spearman_policies"] == pytest.approx(-1.0)


def test_old_rows_have_no_step_level():
    assert step_level([{"policy": "a", "gt_final_coverage_per_seed": [0.1]}]) is None
    assert step_level([]) is None


def test_rows_carry_step_values_only_when_complete():
    r = fb._policy_row("p", [0.9, 0.2], [0.8, 0.3], [0.97, 0.4], [0.85, 0.5], [[1, 2, 3], [1, 2, 3]],
                       ([0.1, 0.2], [30.0, 151.0], [40.0, 151.0]))
    assert r["step_coverage_abs_error"] == pytest.approx(0.15) and r["gt_steps_to_success_per_seed"] == [30.0, 151.0]
    old = fb._policy_row("p", [0.9, 0.2], [0.8, 0.3], [0.97, 0.4], [0.85, 0.5], [[1, 2, 3], [1, 2, 3]], ([], [], []))
    assert "step_coverage_abs_error" not in old and old["gt_final_coverage"] == r["gt_final_coverage"]


def test_oracle_on_a_short_horizon_has_no_per_step_error_and_batch_matches():
    kw = dict(expert_eps=[0.0], references=True, seeds=2, horizon=12, bootstrap=0, verbose=False)
    a, b = fb.run_benchmark("oracle", **kw), fb.run_benchmark("oracle", batch=True, **kw)
    for x, y in zip(a["policies"], b["policies"]):
        assert x["step_coverage_abs_error_per_seed"] == y["step_coverage_abs_error_per_seed"]
        assert x["wm_steps_to_success_per_seed"] == y["wm_steps_to_success_per_seed"]
        assert len(x["gt_steps_to_success_per_seed"]) == 2
    hold = next(r for r in a["policies"] if r["policy"] == "hold")
    assert hold["step_coverage_abs_error"] == pytest.approx(0.0)       # nothing moves: model and physics agree
    assert hold["gt_steps_to_success_per_seed"] == [13.0, 13.0]       # never succeeds: horizon + 1


def test_steps_to_success_matches_the_physics_curve():
    """On a full episode the recorded physics step equals the first step of the cached coverage curve at success."""
    from modo_sim.bench.metrics import SUCCESS_COVERAGE
    from modo_sim.bench.policies import make_policy
    from modo_sim.bench.protocol import run_ground_truth

    res = fb.run_benchmark("oracle", expert_eps=[0.0], references=False, seeds=1, horizon=150, bootstrap=0,
                           verbose=False)
    got = res["policies"][0]["gt_steps_to_success_per_seed"][0]
    cov = run_ground_truth(make_policy(("expert", 0.0)), 200000, 150, 2, matched=True, n_frames=2)[4]
    hit = np.flatnonzero(np.asarray(cov)[2:] >= SUCCESS_COVERAGE)       # the steps after the two context frames
    want = float(150 - (len(cov) - 2) + hit[0] + 1) if hit.size else 151.0
    assert got == want


def test_verdict_report_prints_and_writes_step_level(tmp_path, capsys):
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import verdict_report as vr

    res = fb.run_benchmark("oracle", expert_eps=[0.0], seeds=2, horizon=10, bootstrap=0, verbose=False)
    f = tmp_path / "r.json"
    f.write_text(json.dumps(res))
    vr.main([str(f), "--out", str(tmp_path / "v.json")])
    out = json.loads((tmp_path / "v.json").read_text())
    assert out[0]["step_level"]["steps_to_success"]["episodes"] == 2 * len(res["policies"])
    assert " step " in capsys.readouterr().out

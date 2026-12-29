# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Occlusion track: pixel world models see the SO-ARM100 over the pusher (issue #467)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

import modo_sim  # noqa: F401  (registers the environments)
from modo_sim.bench.arm_view import ArmView, occlusion_levels
from modo_sim.bench.fidelity import run_benchmark

ROOT = Path(__file__).resolve().parents[1]


def _state(pusher, block=(0.0, 0.0), yaw=0.0):
    s = np.zeros(11)
    s[0:2], s[4:6], s[6:8] = pusher, block, (np.cos(yaw), np.sin(yaw))
    return s


@pytest.fixture(scope="module")
def view():
    v = ArmView()
    yield v
    v.close()


def test_occlusion_depends_on_where_the_arm_reaches(view):
    assert view.occlusion(_state((-0.25, -0.25))) == 0.0          # the arm comes from the south edge, clear of the T
    heavy = view.occlusion(_state((-0.05, 0.15)))                  # reaching across the T
    assert 0.5 < heavy <= 1.0
    assert view.occlusion(_state((0.05, -0.05))) < heavy


def test_frames_are_deterministic_and_show_the_arm(view):
    env = gym.make("ModoPushT-v0", obs_mode="rgb_state").unwrapped
    obs, _ = env.reset(seed=3)
    states = np.stack([obs["state"]] * 2 + [_state((-0.05, 0.15))])
    f1, o1 = view.frames(states, 128, 128)
    f2, o2 = view.frames(states, 128, 128)
    assert f1.shape == (3, 128, 128, 3) and f1.dtype == np.uint8
    assert np.array_equal(f1, f2) and np.array_equal(o1, o2) and o1[2] > 0.5
    plain = env.backend.render_rgb(128, 128)
    assert np.mean(np.any(f1[0] != plain, axis=-1)) > 0.02        # the arm is in the picture
    env.close()


def test_occlusion_levels_bins_episodes():
    rows = [{"policy": "a", "gt_final_coverage_per_seed": [1.0, 0.2, 0.9], "wm_final_coverage_per_seed": [1.0, 0.6, 0.97],
             "occlusion_per_seed": [0.0, 0.1, 1.0]},
            {"policy": "b", "gt_final_coverage_per_seed": [0.5, 0.5, 0.5], "wm_final_coverage_per_seed": [0.5, 0.5, 0.5],
             "occlusion_per_seed": [0.05, 0.3, 0.02]}]
    lv = occlusion_levels(rows)
    assert [x["episodes"] for x in lv] == [2, 2, 2]
    assert lv[0]["mean_abs_coverage_gap"] == pytest.approx(0.0) and lv[0]["success_agreement"] == 1.0
    assert lv[1]["mean_abs_coverage_gap"] == pytest.approx(0.2) and lv[1]["mean_occlusion"] == pytest.approx(0.075)
    assert lv[2]["success_agreement"] == 0.5 and lv[2]["mean_occlusion"] == pytest.approx(0.65)
    assert occlusion_levels(rows, edges=(0.0, 1.0))[0]["episodes"] == 6
    with pytest.raises(ValueError, match="view='arm'"):
        occlusion_levels([{"policy": "c", "gt_final_coverage_per_seed": [], "wm_final_coverage_per_seed": []}])


def test_tiny_run_records_occlusion_and_keeps_physics(tmp_path):
    kw = dict(seeds=2, horizon=6, bootstrap=0, references=False, expert_eps=[0.0, 0.5], verbose=False)
    arm = run_benchmark("oracle", view="arm", **kw)
    plain = run_benchmark("oracle", **kw)
    s = arm["summary"]
    assert s["view"] == "arm" and s["world_model"] == plain["summary"]["world_model"] + "+arm_view"
    assert "view" not in plain["summary"] and "occlusion_levels" not in plain["summary"]
    assert sum(level["episodes"] for level in s["occlusion_levels"]) == 4
    for a, p in zip(arm["policies"], plain["policies"]):
        assert len(a["occlusion_per_seed"]) == 2 and all(0.0 <= o <= 1.0 for o in a["occlusion_per_seed"])
        assert "occlusion_per_seed" not in p
        # the oracle reads states, not frames, and physics is unchanged: the same scores
        assert a["gt_final_coverage_per_seed"] == p["gt_final_coverage_per_seed"]
        assert a["wm_final_coverage_per_seed"] == p["wm_final_coverage_per_seed"]
    with pytest.raises(ValueError, match="view"):
        run_benchmark("oracle", view="side", **kw)
    with pytest.raises(ValueError, match="ModoPushT-v0"):
        run_benchmark("oracle", view="arm", env_id="ModoPushL-v0", **kw)
    path = tmp_path / "arm.json"
    path.write_text(json.dumps(arm))
    spec = importlib.util.spec_from_file_location("occlusion_track_script", ROOT / "benchmarks" / "occlusion_track.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    table = mod.table(json.loads(path.read_text()))
    assert table.startswith("| occlusion |") and table.count("\n") == 4
    with pytest.raises(ValueError, match="view arm"):
        mod.table(plain)

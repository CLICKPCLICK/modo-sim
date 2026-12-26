# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""modo-eval --shift: score under shifted physics (issue #127)."""
import json

import gymnasium as gym
import numpy as np
import pytest

from modo_sim import cli
from modo_sim.bench.shift import SHIFTS, register_shift, shift_env_id, shift_xml
from modo_sim.physics.mujoco_backend import DEFAULT_SCENE_PATH

TINY = {"steps": (), "expert_eps": (), "seeds": 1, "horizon": 30, "about": "test track: random + hold"}


@pytest.fixture
def tiny_track(monkeypatch):
    monkeypatch.setitem(cli.TRACKS, "tiny", TINY)
    return "tiny"


def test_variants_change_one_thing_and_register(tmp_path, monkeypatch):
    monkeypatch.setenv("MODO_CACHE", str(tmp_path))
    base = DEFAULT_SCENE_PATH.read_text()
    for name in SHIFTS:
        assert shift_xml(base, name) != base
        env_id = register_shift(name)
        assert env_id == shift_env_id(name) and register_shift(name) == env_id
        env = gym.make(env_id, obs_mode="state").unwrapped
        nominal = gym.make("ModoPushT-v0", obs_mode="state").unwrapped
        o1, _ = env.reset(seed=200000)
        o0, _ = nominal.reset(seed=200000)
        np.testing.assert_array_equal(o1["state"], o0["state"])          # same start state
        m, m0 = env.backend.model, nominal.backend.model
        assert not (np.array_equal(m.dof_frictionloss, m0.dof_frictionloss) and np.array_equal(m.body_mass, m0.body_mass))
        env.close()
        nominal.close()
    with pytest.raises(ValueError):
        shift_xml(base, "icy")


def test_shift_track_runs_end_to_end_with_the_oracle(tmp_path, tiny_track, monkeypatch, capsys):
    monkeypatch.setenv("MODO_CACHE", str(tmp_path))
    out = tmp_path / "shift.json"
    rc = cli.main(["--world-model", "oracle", "--track", tiny_track, "--shift", "heavy", "--skip-check",
                   "--workers", "2", "--out", str(out), "--gt-cache", str(tmp_path / "gt")])
    assert rc == 0
    r = json.loads(out.read_text())
    assert r["summary"]["shift"] == "heavy" and r["summary"]["env_id"] == shift_env_id("heavy")
    assert {p["policy"] for p in r["policies"]} == {"random", "hold"}
    printed = capsys.readouterr().out
    assert "runs in one process" in printed and "not a leaderboard track" in printed


def test_nominal_track_is_unchanged(tmp_path, tiny_track):
    from modo_sim.bench.fidelity import run_benchmark

    out = tmp_path / "nominal.json"
    assert cli.main(["--world-model", "oracle", "--track", tiny_track, "--skip-check", "--workers", "1",
                     "--out", str(out), "--gt-cache", str(tmp_path / "gt")]) == 0
    r = json.loads(out.read_text())
    assert "shift" not in r["summary"] and r["summary"]["env_id"] == "ModoPushT-v0"
    direct = run_benchmark("oracle", seeds=1, horizon=30, bootstrap=1000, batch=True, gt_cache=tmp_path / "gt2")
    key = ("policy", "gt_final_coverage", "wm_final_coverage", "gt_final_coverage_per_seed", "wm_final_coverage_per_seed")
    assert [{k: p[k] for k in key} for p in r["policies"]] == [{k: p[k] for k in key} for p in direct["policies"]]


def test_help_describes_shift(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    assert "--shift {slippery,sticky,heavy}" in capsys.readouterr().out

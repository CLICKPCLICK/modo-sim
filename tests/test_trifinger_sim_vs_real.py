# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Sim-trained vs real-trained TriFinger push world model on held-out real episodes (issue #461), on fixtures."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

from modo_sim.real import RealEpisode, write_episodes  # noqa: E402
from modo_sim.real import trifinger as tf  # noqa: E402
from modo_sim.real import trifinger_dynamics as td  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("tf_sim_vs_real", ROOT / "benchmarks" / "trifinger_sim_vs_real.py")
svr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(svr)

SMALL = td.Config(members=2, hidden=32, blocks=1, steps=150, batch=64, lr=3e-3, val_fraction=0.2, seed=3,
                  save_every=50)
CUBE, JOINT, GOAL = td.CUBE, tf.PUSH_SLICES["robot_observation/position"][0], td.GOAL
QUAT = td.QUAT


def _episodes(kind, n=10, steps=40, seed=0):
    """The cube drifts with the first finger's torque; the simulated cube drifts three times as far."""
    gain = 0.002 if kind == "real" else 0.006
    rng = np.random.default_rng(seed + (0 if kind == "real" else 100))
    out = []
    for k in range(n):
        o = np.zeros((steps, tf.OBS_DIM), np.float32)
        a = rng.uniform(-0.3, 0.3, (steps, 9)).astype(np.float32)
        o[0, CUBE] = rng.normal(0, 0.02, 3)
        o[0, QUAT] = [0, 0, 0, 1]
        o[0, GOAL] = rng.normal(0, 0.02, 3)
        for t in range(steps - 1):
            o[t + 1] = o[t]
            o[t + 1, JOINT] += 0.01 * a[t]
            o[t + 1, CUBE] += gain * np.array([a[t, :3].mean(), a[t, 3:6].mean(), 0.0])
            o[t + 1, td.ACHIEVED] = o[t + 1, CUBE]
            o[t + 1, td.LAST_ACTION] = a[t]
        success = bool(np.linalg.norm(o[-1, CUBE] - o[0, GOAL]) < 0.02)
        out.append(RealEpisode(f"{kind}/{k}", "fixture", "trifinger-pro", "cube-push", "CC BY 4.0", "fixture",
                               actions=a, observations={"obs": o}, success=success, rate_hz=50.0))
    return out


def test_quaternion_angle():
    q = np.array([0, 0, np.sin(np.pi / 8), np.cos(np.pi / 8)])            # 45 degrees about z
    assert td.quaternion_angle_deg(q, [0, 0, 0, 1]) == pytest.approx(45.0)
    assert td.quaternion_angle_deg(-q, q) == pytest.approx(0.0, abs=1e-6)  # q and -q: the same rotation


def test_heldout_split_and_budget():
    real = _episodes("real")
    pool, held = svr.heldout_split(real, 0.2, 0)
    assert len(held) == 2 and not {e.episode_id for e in pool} & {e.episode_id for e in held}
    assert svr.heldout_split(real[::-1], 0.2, 0)[1][0].episode_id in {e.episode_id for e in held}  # order-free
    taken = svr.take_transitions(pool, 100, 0)
    assert svr.n_transitions(taken) == 100 and len(taken[-1].actions) == len(taken[-1].observations["obs"])
    with pytest.raises(ValueError, match="only"):
        svr.take_transitions(pool, 10_000, 0)


def test_both_sources_same_budget_and_heldout(tmp_path):
    sim, real = _episodes("sim"), _episodes("real")
    rs = svr.train_and_evaluate("sim", sim, real, tmp_path / "sim", SMALL, log=lambda *_: None)
    rr = svr.train_and_evaluate("real", sim, real, tmp_path / "real", SMALL, log=lambda *_: None)
    assert rs["summary"]["transitions"] == rr["summary"]["transitions"] == svr.n_transitions(
        svr.heldout_split(real, 0.2, 0)[0])
    assert rs["heldout_episode_ids"] == rr["heldout_episode_ids"]
    for r in (rs, rr):
        assert r["summary"]["H10"]["cube_deg_median"] is not None and 0.0 <= r["summary"]["outcome_agreement"] <= 1.0
        assert len(r["episodes"]) == 2 and set(r["episodes"][0]) >= {"logged_success", "predicted_success"}
    cmp = svr.compare(rs, rr)
    # the simulated cube moves three times as far: the real-trained model predicts real pushes better
    assert cmp["rows"]["H10_cube_cm_median"]["gap"] < 0
    with pytest.raises(ValueError, match="sim-trained result first"):
        svr.compare(rr, rs)
    with pytest.raises(ValueError, match="source"):
        svr.train_and_evaluate("both", sim, real, tmp_path / "x", SMALL)


def test_script_train_and_compare(tmp_path, capsys):
    write_episodes(tmp_path / "sim", _episodes("sim", n=5))
    write_episodes(tmp_path / "real", _episodes("real", n=5))
    common = ["--sim-records", str(tmp_path / "sim"), "--real-records", str(tmp_path / "real"), "--members", "2",
              "--hidden", "16", "--blocks", "1", "--steps", "20", "--batch", "32", "--stride", "10"]
    for src in ("sim", "real"):
        assert svr.main(["train", "--source", src, "--out", str(tmp_path / src / "run"), *common]) == 0
    sim_res, real_res = (tmp_path / s / "run" / "result.json" for s in ("sim", "real"))
    res = json.loads(real_res.read_text())
    assert res["track"] == "trifinger-sim-vs-real" and set(res["records"]) == {"sim", "real"}
    assert svr.main(["compare", str(sim_res), str(real_res), "--out", str(tmp_path / "gap.json")]) == 0
    assert "| outcome_agreement |" in capsys.readouterr().out and (tmp_path / "gap.json").exists()

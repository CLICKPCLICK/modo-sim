# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""modo-eval real (issue #399) on a synthetic source with known answers.

The "real" episodes are recorded in MuJoCo itself, so the physics oracle must reproduce every real outcome and
the frozen world must report each episode's start coverage.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from modo_sim.real.records import RealEpisode, write_episodes

STARTS = {"s0": (0.05, -0.04, 0.6, -0.12, -0.10), "s1": (-0.06, 0.05, -0.9, 0.10, 0.12),
          "s2": (0.02, 0.07, 2.0, 0.0, -0.15)}


def _record(tmp_path):
    import gymnasium as gym

    import modo_sim  # noqa: F401

    rng = np.random.default_rng(0)
    env = gym.make("ModoPushT-v0", obs_mode="state")
    eps, starts_cov = [], {}
    policies = {"towards": None, "hold": np.zeros((30, 2), np.float32)}
    for pol, fixed in policies.items():
        for sid, st in STARTS.items():
            env.reset(seed=0)
            b = env.unwrapped.backend
            b.set_start_pose(*st)
            starts_cov[sid] = b.coverage_metrics()[0]
            if fixed is None:   # push towards the block, with noise
                d = np.array(st[:2]) - np.array(st[3:])
                acts = np.clip(np.tile(d / np.linalg.norm(d), (30, 1)) * 0.8 + rng.normal(0, 0.2, (30, 2)), -1, 1)
            else:
                acts = fixed
            for a in acts:
                env.step(a.astype(np.float32))
            xy, yaw, _ = b.get_t_block_state()
            eps.append(RealEpisode(episode_id=f"{pol}/{sid}", source="synthetic-mujoco", robot="none", task="push-t",
                                   licence="CC0-1.0", citation="test", policy_id=pol, start_state_id=sid,
                                   start_state={"t_pose": st[:3], "pusher_xy": st[3:]},
                                   actions=np.asarray(acts, np.float32), score=b.coverage_metrics()[0],
                                   final_pose=[float(xy[0]), float(xy[1]), float(yaw)]))
    env.close()
    write_episodes(tmp_path / "src", eps)
    return eps, starts_cov


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("real")
    eps, cov = _record(tmp)
    return tmp / "src", eps, cov


def test_oracle_reproduces_real_outcomes(source, tmp_path):
    from modo_sim.bench.verify import check_file
    from modo_sim.cli import main

    src, eps, _ = source
    out = tmp_path / "oracle_real.json"
    assert main(["real", "--world-model", "oracle", "--source", str(src), "--out", str(out)]) == 0
    doc = json.loads(out.read_text())
    rows = doc["summary"]["per_episode"]
    assert len(rows) == len(eps)
    for r in rows:
        assert abs(r["real"] - r["imagined"]) < 0.02, r
        assert r["agree"]
    assert doc["summary"]["ground_truth"] == "real" and doc["summary"]["start_pose_ids"] == list(STARTS)
    status, msgs = check_file(out)
    assert status == "OK", msgs


def test_frozen_world_reports_the_start(source, tmp_path):
    from modo_sim.bench.real_eval import evaluate
    from modo_sim.real.records import read_episodes

    src, _, cov = source
    doc = evaluate("frozen", read_episodes(src))
    for r in doc["summary"]["per_episode"]:
        assert r["imagined"] == pytest.approx(cov[r["start_pose_id"]], abs=1e-6)


def test_flag_form_and_outcome_from_final_pose(source, tmp_path):
    from modo_sim.bench.real_eval import evaluate
    from modo_sim.cli import main

    src, eps, _ = source
    assert main(["--real", str(src), "--world-model", "frozen"]) == 0
    no_score = [RealEpisode(**{**e.__dict__, "score": None}) for e in eps]
    doc = evaluate("oracle", no_score)
    assert all(r["real_outcome_from"].startswith("coverage of") for r in doc["summary"]["per_episode"])
    assert all(r["agree"] for r in doc["summary"]["per_episode"])


def test_help_lists_sources(capsys):
    from modo_sim.bench.real_eval import main

    with pytest.raises(SystemExit):
        main(["--help"])
    assert "records folder" in capsys.readouterr().out


def test_mismatched_start_poses_refused(source):
    from modo_sim.bench.real_eval import evaluate

    _, eps, _ = source
    with pytest.raises(ValueError, match="same start poses"):
        evaluate("frozen", [e for e in eps if e.episode_id != "hold/s2"])


def test_action_units():
    from modo_sim.bench.real_eval import modo_actions

    a = modo_actions(np.array([[0.02, -0.01]]), "metres", 2)
    assert a.shape == (2, 2) and np.allclose(a, [[0.5, -0.25]] * 2)
    with pytest.raises(ValueError, match="range"):
        modo_actions(np.array([[0.1, 0]]), "metres", 1)

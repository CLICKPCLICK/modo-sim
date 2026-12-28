# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Start states matched to real data (issue #466): reset option, real starts, sampler, start list, script."""
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

import modo_sim.env  # noqa: F401
from modo_sim.bench.splits import DEV_LAST_SEED, TEST_FIRST_SEED
from modo_sim.real import RealEpisode
from modo_sim.real import start_states as ss

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import start_distribution as sd  # noqa: E402

POSE = {"t_x": 0.05, "t_y": -0.08, "t_yaw": 1.2, "pusher_x": -0.15, "pusher_y": 0.12}


def test_reset_from_a_given_start_pose_and_default_unchanged():
    env = gym.make("ModoPushT-v0", obs_mode="state").unwrapped
    a, _ = env.reset(seed=200001)
    b, _ = env.reset(seed=200001, options=None)
    np.testing.assert_array_equal(a["state"], b["state"])
    obs, info = env.reset(seed=200001, options={"start_pose": POSE})
    st = obs["state"]
    assert np.allclose(st[[0, 1, 4, 5]], [POSE["pusher_x"], POSE["pusher_y"], POSE["t_x"], POSE["t_y"]], atol=1e-9)
    assert np.isclose(np.arctan2(st[7], st[6]), POSE["t_yaw"]) and np.allclose(st[[2, 3, 8, 9, 10]], 0)
    assert 0.0 <= info["coverage"] <= 1.0
    env.close()


def test_to_goal_frame():
    goal = np.array([0.5, 0.1, np.pi / 2])
    assert np.allclose(ss.to_goal_frame(goal, goal, 1.0), 0)
    # 2 cm along the goal's own x axis (world +y), real T twice Modo's size -> 1 cm along Modo's x
    p = np.array([0.5, 0.12, np.pi / 2 + 0.3])
    assert np.allclose(ss.to_goal_frame(p, goal, 2.0), [0.01, 0.0, 0.3], atol=1e-12)


def _episode(k, start, final, n=20, bad_start=0):
    """A real-frame episode from ``start`` (x, y, yaw, px, py) to ``final`` (x, y, yaw); first frames unconfident."""
    t = np.linspace(start[:3], final, n)
    score = np.full(n, 0.99)
    score[:bad_start] = 0.5
    pusher = np.linspace(start[3:], np.asarray(final[:2]) + 0.1, n)
    return RealEpisode(f"ep/{k}", "fixture", "ur5", "push-t", "CC BY 4.0", "fixture",
                       observations={"t_track": np.column_stack([t, score, np.full(n, 800.0)]), "pusher_xy": pusher,
                                     "vis_frac": np.full(n, 0.9)})


def test_real_starts_in_modo_frame():
    goal = np.array([0.6, 0.0, 0.0])
    starts = [np.array([0.7, 0.05, 1.0, 0.45, -0.1]), np.array([0.5, -0.06, -0.5, 0.75, 0.1]),
              np.array([0.62, 0.1, 2.0, 0.6, -0.2])]
    eps = [_episode(k, s, goal, bad_start=(3 if k == 1 else 0)) for k, s in enumerate(starts)]
    eps.append(_episode(9, starts[0], goal, bad_start=20))          # never confident
    r = ss.real_starts(eps, scale=2.0)
    assert np.allclose(r["goal"], goal) and r["skipped"] == ["ep/9"] and len(r["episodes"]) == 3
    np.testing.assert_allclose(r["starts"][0], [0.05, 0.025, 1.0, -0.075, -0.05], atol=1e-12)
    # episode 1 starts at its first confident frame (frame 3), not frame 0
    t3 = eps[1].observations["t_track"][3, :3]
    np.testing.assert_allclose(r["starts"][1][:3], ss.to_goal_frame(t3, goal, 2.0), atol=1e-12)


def _cloud(n=40, seed=0):
    rng = np.random.default_rng(seed)
    t = rng.normal([0.08, -0.05], 0.02, (n, 2))
    yaw = rng.normal(1.0, 0.2, n)
    p = t + rng.normal([0.0, 0.2], 0.02, (n, 2))
    return np.column_stack([t, yaw, p])


def test_sampler_is_seeded_valid_and_close_to_the_data():
    S = _cloud()
    sm = ss.StartSampler(S, clearance=0.1)
    a, b = sm.sample(200, seed=3), sm.sample(200, seed=3)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, sm.sample(200, seed=4))
    assert all(ss.valid_start(s, 0.1) for s in a)
    assert np.all(sm.bandwidth > 0) and np.all(sm.bandwidth < S.std(0) + 1e-9)
    np.testing.assert_allclose(a.mean(0), S.mean(0), atol=0.02)
    # unlike Modo's uniform reset, the blocks stay where the real ones were
    assert abs(a[:, 0].mean() - 0.08) < 0.02 and a[:, 2].std() < 0.5
    with pytest.raises(ValueError):
        ss.StartSampler(S[:1], clearance=0.1)
    far = S.copy()
    far[:, :2] += 1.0                                             # outside Modo's workspace
    with pytest.raises(RuntimeError, match="outside"):
        ss.StartSampler(far, clearance=0.1).sample(3, 0, max_tries=10)


def test_yaw_is_wrapped():
    S = _cloud()
    S[:, 2] = np.pi - 0.05 + np.random.default_rng(1).normal(0, 0.03, len(S))
    s = ss.StartSampler(S, clearance=0.1).sample(100, 0)
    assert np.all(np.abs(s[:, 2]) <= np.pi) and np.all(np.abs(np.abs(s[:, 2]) - np.pi) < 0.3)


def test_start_list_hash_and_ids(tmp_path):
    doc = ss.make_start_list(_cloud(5), source={"fixture": True})
    assert doc["n"] == 5 and doc["poses"][0]["id"] == ss.REAL_FIRST_ID
    ids = [p["id"] for p in doc["poses"]]
    assert all(DEV_LAST_SEED < i < TEST_FIRST_SEED for i in ids)   # apart from dev and locked test seeds
    p = tmp_path / "s.json"
    p.write_text(json.dumps(doc))
    assert ss.load_start_list(p)["sha256"] == doc["sha256"]
    doc["poses"][2]["t_x"] += 0.01
    p.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="SHA-256"):
        ss.load_start_list(p)


def test_uniform_starts_are_the_benchmark_resets():
    u = ss.uniform_starts(2, 200000)
    env = gym.make("ModoPushT-v0", obs_mode="state").unwrapped
    st, _ = env.reset(seed=200001)
    assert u[1]["id"] == 200001 and np.isclose(u[1]["t_x"], st["state"][4])
    env.close()


def test_script_fit_and_rank_with_resume(tmp_path):
    goal = np.array([0.6, 0.0, 0.0])
    eps = [_episode(k, np.r_[goal[:2] + 0.05 * np.array([np.cos(k), np.sin(k)]), 0.8 + 0.1 * k,
                             goal[:2] + 0.12 * np.array([np.cos(k + 2), np.sin(k + 2)])], goal) for k in range(6)]
    T = np.concatenate([e.observations["t_track"] for e in eps])
    S = np.concatenate([e.observations["pusher_xy"] for e in eps])
    ep = np.repeat(np.arange(6), 20)
    track = tmp_path / "track.npz"
    np.savez(track, T=T, S=S, ep=ep, vis_frac=np.full(len(T), 0.9), scale=np.float64(1.0))
    lst = tmp_path / "starts.json"
    assert sd.main(["fit", "--track", str(track), "--n", "2", "--out", str(lst)]) == 0
    doc = ss.load_start_list(lst)
    assert doc["n"] == 2 and doc["source"]["real_episodes"] == 6
    out = tmp_path / "run"
    args = ["rank", "--starts", str(lst), "--expert-eps", "0", "--uniform-seeds", "2", "--horizon", "8",
            "--out-dir", str(out)]
    assert sd.main(args) == 0
    res = json.loads((out / "start_distribution.json").read_text())
    assert set(res["mean_final_coverage"]) == {"uniform", "real"} and res["real"]["sha256"] == doc["sha256"]
    assert set(res["mean_final_coverage"]["real"]) == {"expert_eps0", "random", "hold"}
    lines = (out / "episodes.jsonl").read_text().splitlines()
    assert len(lines) == 3 * (2 + 2)
    assert sd.main(args) == 0                                      # resumes: nothing to redo
    assert (out / "episodes.jsonl").read_text().splitlines() == lines

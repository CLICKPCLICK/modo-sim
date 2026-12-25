# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Short branches with noisy expert actions (issue #100): starts, lengths, noise, determinism, file format."""

import importlib.util
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from modo_sim.data import _expert_actions, branch_starts, collect_expert_branches, episode_path, load_episode

ROOT = Path(__file__).resolve().parents[1]
KW = dict(n_branches=3, branch_len=5, expert_steps=30)


def test_branch_starts_are_distinct_sorted_and_in_range():
    s = branch_starts(30, 5, np.random.default_rng(0))
    assert len(s) == 5 and len(set(s)) == 5 and np.all(np.diff(s) > 0) and s.min() >= 0 and s.max() < 30
    assert list(branch_starts(3, 10, np.random.default_rng(0))) == [0, 1, 2]


@pytest.fixture(scope="module")
def branches():
    return collect_expert_branches(0, noise=0.3, **KW)


def test_shapes_starts_and_lengths(branches):
    assert len(branches) == 3
    for j, (ep, st) in enumerate(branches):
        assert ep["rgb"].shape == (6, 128, 128, 3) and ep["state"].shape == (6, 11) and ep["action"].shape == (5, 2)
        assert ep["coverage"].shape == (5,) and int(ep["branch_index"]) == j and int(ep["seed"]) == 0
        assert 0 <= int(ep["branch_start"]) < KW["expert_steps"] and st.steps == 5 and st.seed == j
        assert np.all(np.abs(ep["action"]) <= 1)
    assert len({int(ep["branch_start"]) for ep, _ in branches}) == 3


def test_branch_starts_where_the_expert_was(branches):
    env = gym.make("ModoPushT-v0", obs_mode="state", max_episode_steps=10**9)
    env.reset(seed=0)
    plan = _expert_actions(env, KW["expert_steps"])
    ep = branches[1][0]
    obs, _ = env.reset(seed=0)
    for a in plan[:int(ep["branch_start"])]:
        obs, *_ = env.step(a)
    env.close()
    assert np.array_equal(obs["state"], ep["state"][0])


def test_deterministic_and_noise_changes_actions(branches):
    again = collect_expert_branches(0, noise=0.3, **KW)
    clean = collect_expert_branches(0, noise=0.0, **KW)
    for (a, _), (b, _), (c, _) in zip(branches, again, clean):
        for k in a:
            assert np.array_equal(a[k], b[k]), k
        assert int(a["branch_start"]) == int(c["branch_start"])
        assert not np.array_equal(a["action"], c["action"])


def test_files_load_with_the_world_model_trainer(tmp_path):
    collect_expert_branches(1, noise=0.3, out_dir=tmp_path / "data", **KW)
    paths = [episode_path(tmp_path / "data", 1 * 3 + j) for j in range(3)]
    assert all(p.exists() for p in paths) and "branch_start" in load_episode(paths[0])
    spec = importlib.util.spec_from_file_location("train_world_model", ROOT / "training" / "train_world_model.py")
    tw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tw)
    d = tw.build_cache(tmp_path / "data", 3, 64, tmp_path / "cache.npz")
    assert int(d["n_episodes"]) == 3 and len(d["states"]) == 3 * 6 and len(d["actions"]) == 3 * 6


def test_generator_command(tmp_path):
    import json
    import subprocess
    import sys

    r = subprocess.run([sys.executable, str(ROOT / "training" / "generate_dataset.py"), "--policy", "expert-branches",
                        "--episodes", "1", "--first-seed", "2", "--branches", "2", "--branch-len", "3",
                        "--max-steps", "20", "--workers", "1", "--out", str(tmp_path / "d")],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    meta = json.loads((tmp_path / "d" / "metadata.json").read_text())
    assert meta["num_episodes"] == 2 and meta["branch_len"] == 3 and meta["branches_per_run"] == 2
    assert [e["seed"] for e in meta["episodes"]] == [4, 5]

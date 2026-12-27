# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""PPO policy family for the Fidelity Benchmark (issue #25)."""
import numpy as np
import pytest

pytest.importorskip("stable_baselines3")

from modo_sim.bench import ppo_policy as pp  # noqa: E402
from modo_sim.bench.policies import POLICY_KINDS, make_policy  # noqa: E402

TINY = {"n_envs": 1, "n_steps": 64, "batch_size": 32, "log": lambda m: None}


@pytest.fixture(scope="module")
def pool(tmp_path_factory):
    out = tmp_path_factory.mktemp("ppo")
    return out, pp.train_pool(out, (64, 128), **TINY)


def test_pool_snapshots_and_resume(pool, tmp_path):
    out, paths = pool
    assert [p.name for p in paths] == ["ppo_pusht_64.zip", "ppo_pusht_128.zip"] and all(p.exists() for p in paths)
    assert [pp.budget_of(p) for p in paths] == [64, 128]
    mtime = paths[0].stat().st_mtime_ns
    assert pp.train_pool(out, (64, 128), **TINY) == paths                # nothing to do
    paths[1].unlink()                                                     # a run stopped after the first budget
    again = pp.train_pool(out, (64, 128), **TINY)
    assert again[1].exists() and paths[0].stat().st_mtime_ns == mtime     # resumed, the first snapshot kept
    from stable_baselines3 import PPO

    assert PPO.load(str(again[1])).num_timesteps >= 128


def test_policy_is_deterministic_and_commands_a_position(pool):
    _, paths = pool
    assert "ppo" in POLICY_KINDS
    pol = make_policy(("ppo", str(paths[-1])))
    assert pol.name == "ppo_pusht_128"
    s = np.zeros(11, np.float32)
    s[:2] = [0.1, -0.05]
    s[6] = 1.0
    pol.reset(200000)
    a = pol([s])
    np.testing.assert_array_equal(a, pol([s]))
    delta = pol.act_delta(s)
    np.testing.assert_allclose(a, np.clip((s[:2] + delta * pol.b.action_scale) / pol.b.workspace_limit, -1, 1),
                               rtol=1e-6)


def test_benchmark_batch_matches_single_and_cli_flag(pool, tmp_path):
    import json
    import sys

    from modo_sim.bench import fidelity as fb

    _, paths = pool
    kw = dict(extra_specs=[("ppo", str(paths[0]))], references=False, seeds=2, horizon=6, bootstrap=0)
    a, b = fb.run_benchmark("oracle", batch=False, **kw), fb.run_benchmark("oracle", batch=True, **kw)
    assert [p["policy"] for p in a["policies"]] == ["ppo_pusht_64"]
    assert a["policies"][0]["gt_final_coverage_per_seed"] == b["policies"][0]["gt_final_coverage_per_seed"]
    assert a["policies"][0]["wm_final_coverage_per_seed"] == b["policies"][0]["wm_final_coverage_per_seed"]
    out = tmp_path / "r.json"
    argv = sys.argv
    try:
        sys.argv = ["fidelity", "--world-model", "oracle", "--ppo-policies", *map(str, paths), "--no-references",
                    "--seeds", "1", "--horizon", "5", "--bootstrap", "0", "--out", str(out)]
        fb.main()
    finally:
        sys.argv = argv
    assert [p["policy"] for p in json.loads(out.read_text())["policies"]] == ["ppo_pusht_64", "ppo_pusht_128"]


def _state(pusher, block, yaw=0.0):
    s = np.zeros(11, np.float32)
    s[0:2], s[4:6], s[6], s[7] = pusher, block, np.cos(yaw), np.sin(yaw)
    return s


def test_shaping_rewards_progress_not_standing_still():
    target = np.array([0.0, 0.0])
    far = pp.shaping_potential(_state([0.25, 0.25], [0.1, 0.0]), 0.0, target)
    near = pp.shaping_potential(_state([0.0, 0.1], [0.1, 0.0]), 0.0, target)       # pusher at the block's outline
    pushed = pp.shaping_potential(_state([0.0, 0.1], [0.05, 0.0]), 0.0, target)    # block nearer the target
    covered = pp.shaping_potential(_state([0.0, 0.1], [0.05, 0.0]), 0.5, target)
    assert far < near < pushed < covered
    # touching the outline counts as reached: moving the pusher into the block earns nothing more
    edge = pp.shaping_potential(_state([0.0, 0.066 + 0.022 + 0.005], [0.0, 0.0]), 0.0, target)
    inside = pp.shaping_potential(_state([0.0, 0.05], [0.0, 0.0]), 0.0, target)
    assert edge == pytest.approx(inside)


def test_shaped_env_keeps_the_task_and_pays_the_change_of_potential():
    import gymnasium as gym

    import modo_sim  # noqa: F401

    env = pp._shaped_push_class()(gym.make("ModoPushT-v0", obs_mode="state"))
    obs, info = env.reset(seed=200000)
    raw = env.unwrapped._get_obs()["state"]
    np.testing.assert_allclose(obs["state"], raw / pp.STATE_SCALE, rtol=1e-6)
    total, phi0 = 0.0, env._phi
    for _ in range(5):
        obs, r, *_ = env.step(np.zeros(2, np.float32))
        total += r
    assert total == pytest.approx(pp.SHAPING["scale"] * (env._phi - phi0), abs=1e-9)   # telescopes: no reward for waiting
    assert env.unwrapped.spec.id == "ModoPushT-v0"


def test_policy_sees_the_scaled_state(pool, monkeypatch):
    _, paths = pool
    pol = make_policy(("ppo", str(paths[-1])))
    seen = []
    monkeypatch.setattr(pol.net, "predict", lambda obs, deterministic: (seen.append(obs) or np.zeros(2), None))
    s = _state([0.1, -0.05], [0.0, 0.0])
    pol.act_delta(s)
    np.testing.assert_allclose(seen[0]["state"], s / pp.STATE_SCALE)

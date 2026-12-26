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

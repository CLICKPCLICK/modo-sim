# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Control-rate sensitivity (issue #491): env action repeat, the sample-and-hold policy and the comparison script."""
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

import modo_sim.env  # noqa: F401
from modo_sim.bench.policies import SampleHoldPolicy, make_policy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import control_rate as cr  # noqa: E402


def _roll(env, actions, seed=200000):
    env.reset(seed=seed)
    out = []
    for a in actions:
        obs, *_ = env.step(a)
        out.append(env.unwrapped._build_state_vector().copy())
    return np.array(out)


def test_default_action_repeat_is_the_current_behaviour():
    acts = np.random.default_rng(0).uniform(-1, 1, (25, 2)).astype(np.float32)
    a = _roll(gym.make("ModoPushT-v0", obs_mode="state"), acts)
    b = _roll(gym.make("ModoPushT-v0", obs_mode="state", action_repeat=1), acts)
    np.testing.assert_array_equal(a, b)


def test_action_repeat_applies_the_action_for_k_control_steps():
    acts = np.random.default_rng(1).uniform(-1, 1, (10, 2)).astype(np.float32)
    slow = _roll(gym.make("ModoPushT-v0", obs_mode="state", action_repeat=3), acts)
    fast = _roll(gym.make("ModoPushT-v0", obs_mode="state"), np.repeat(acts, 3, axis=0))
    np.testing.assert_array_equal(slow, fast[2::3])
    with pytest.raises(ValueError, match="action_repeat"):
        gym.make("ModoPushT-v0", obs_mode="state", action_repeat=0)


class _Counter:
    name, fingerprint = "counter", "counter"

    def reset(self, seed):
        self.n = 0

    def __call__(self, history):
        self.n += 1
        return np.array([self.n, -self.n], np.float32)


def test_sample_and_hold():
    one = SampleHoldPolicy(_Counter(), 1)
    one.reset(0)
    assert [one([None])[0] for _ in range(4)] == [1, 2, 3, 4] and one.name == "counter"
    three = SampleHoldPolicy(_Counter(), 3)
    three.reset(0)
    assert [three([None])[0] for _ in range(7)] == [1, 1, 1, 2, 2, 2, 3]
    assert three.name == "counter@16.6667Hz" and three.fingerprint == "hold3:counter"
    three.reset(5)
    assert three([None])[0] == 1
    with pytest.raises(ValueError):
        SampleHoldPolicy(_Counter(), 0)


def test_rate_spec():
    p = make_policy(("rate", 2, "expert", 0.25))
    assert p.name == "expert_eps0.25@25Hz" and p.fingerprint.startswith("hold2:expert_eps0.25")
    assert hasattr(p, "b")                       # the planner's backend is reachable through the wrapper
    assert make_policy(("rate", 1, "hold",)).name == "hold"


def test_script_end_to_end_and_default_rate_matches_the_benchmark(tmp_path, monkeypatch):
    monkeypatch.setenv("MUJOCO_GL", "egl")
    out = tmp_path / "cr"
    args = ["--world-model", "oracle", "--expert-eps", "0", "0.5", "--seeds", "2", "--horizon", "12",
            "--divisors", "1", "3", "--bootstrap", "0", "--quiet", "--out-dir", str(out)]
    assert cr.main(args) == 0
    cmp = json.loads((out / "control_rate.json").read_text())
    assert set(cmp["rates"]) == {"1", "3"} and cmp["base_divisor"] == 1
    assert cmp["policies"] == ["expert_eps0", "expert_eps0.5", "hold", "random"]
    assert cmp["rates"]["1"]["physics_vs_base"]["spearman"] == 1.0
    assert cmp["rates"]["3"]["policy_hz"] == pytest.approx(50 / 3)
    r3 = json.loads((out / "rate_3.json").read_text())
    assert r3["summary"]["control_rate"]["divisor"] == 3
    assert {r["policy"] for r in r3["policies"]} == {"expert_eps0@16.6667Hz", "expert_eps0.5@16.6667Hz",
                                                    "hold@16.6667Hz", "random@16.6667Hz"}
    # the default rate is the benchmark as it is
    from modo_sim.bench.fidelity import run_benchmark
    plain = run_benchmark("oracle", expert_eps=[0, 0.5], seeds=2, horizon=12, bootstrap=0, verbose=False)
    r1 = json.loads((out / "rate_1.json").read_text())
    for a, b in zip(sorted(plain["policies"], key=lambda r: r["policy"]), sorted(r1["policies"], key=lambda r: r["policy"])):
        assert a["policy"] == b["policy"]
        assert a["gt_final_coverage_per_seed"] == b["gt_final_coverage_per_seed"]
        assert a["wm_final_coverage_per_seed"] == b["wm_final_coverage_per_seed"]
    # a second run reuses the per-rate results
    (out / "rate_3.json").write_text(json.dumps({**r3, "marker": True}))
    assert cr.main(args) == 0
    assert json.loads((out / "rate_3.json").read_text())["marker"] is True

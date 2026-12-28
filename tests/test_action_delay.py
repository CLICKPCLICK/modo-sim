# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Actuation delay (issue #463): env option, delayed policies and the comparison script."""
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

import modo_sim.env  # noqa: F401
from modo_sim.bench.policies import DelayedPolicy, make_policy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import action_delay as ad  # noqa: E402


def _roll(env, actions, seed=200000):
    env.reset(seed=seed)
    out = []
    for a in actions:
        env.step(a)
        out.append(env.unwrapped._build_state_vector().copy())
    return np.array(out)


ACTS = np.random.default_rng(0).uniform(-1, 1, (30, 2)).astype(np.float32)


@pytest.mark.parametrize("mode", ["delta", "position"])
def test_zero_delay_is_the_base_env_exactly(mode):
    a = _roll(gym.make("ModoPushT-v0", obs_mode="state", action_mode=mode), ACTS)
    b = _roll(gym.make("ModoPushT-v0", obs_mode="state", action_mode=mode, action_delay=0, action_drop=0.0), ACTS)
    np.testing.assert_array_equal(a, b)


def test_delay_shifts_the_actions():
    d = 2
    late = _roll(gym.make("ModoPushT-v0", obs_mode="state", action_mode="delta", action_delay=d), ACTS)
    # delta mode: before the first command arrives the robot applies a zero delta
    shifted = np.r_[np.zeros((d, 2), np.float32), ACTS[:-d]]
    ref = _roll(gym.make("ModoPushT-v0", obs_mode="state", action_mode="delta"), shifted)
    np.testing.assert_array_equal(late, ref)


def test_reset_clears_commands_in_transit():
    env = gym.make("ModoPushT-v0", obs_mode="state", action_mode="delta", action_delay=3)
    first = _roll(env, ACTS[:10])
    second = _roll(env, ACTS[:10])            # a reset in between: same episode again
    np.testing.assert_array_equal(first, second)


def test_drop_is_seeded_and_keeps_the_last_command():
    env = gym.make("ModoPushT-v0", obs_mode="state", action_mode="position", action_drop=0.5)
    a, b = _roll(env, ACTS, seed=5), _roll(env, ACTS, seed=5)
    np.testing.assert_array_equal(a, b)
    base = _roll(gym.make("ModoPushT-v0", obs_mode="state", action_mode="position"), ACTS, seed=5)
    assert not np.array_equal(a, base)
    with pytest.raises(ValueError):
        gym.make("ModoPushT-v0", obs_mode="state", action_delay=-1)
    with pytest.raises(ValueError):
        gym.make("ModoPushT-v0", obs_mode="state", action_drop=1.0)


class _Counter:
    name, fingerprint = "counter", "counter"

    def reset(self, seed):
        self.n = 0

    def __call__(self, history):
        self.n += 1
        return np.array([self.n / 100, 0.0], np.float32)


def test_delayed_policy():
    hist = [np.array([0.0315, 0.0, 0, 0, 0, 0, 1, 0, 0, 0, 0], np.float32)]    # pusher at x = 0.1 of workspace
    p = DelayedPolicy(_Counter(), 2)
    p.reset(0)
    out = [float(p(hist)[0]) for _ in range(5)]
    assert out == pytest.approx([0.1, 0.1, 0.01, 0.02, 0.03])                 # holds the pusher, then 2 steps late
    assert p.name == "counter+delay2" and p.fingerprint == "delay2:counter"
    same = DelayedPolicy(_Counter(), 0)
    same.reset(0)
    assert [float(same(hist)[0]) for _ in range(3)] == pytest.approx([0.01, 0.02, 0.03]) and same.name == "counter"
    lossy = DelayedPolicy(_Counter(), 0, drop=0.5)
    lossy.reset(7)
    a = [float(lossy(hist)[0]) for _ in range(20)]
    lossy.reset(7)
    assert a == [float(lossy(hist)[0]) for _ in range(20)]                    # seeded by the start state
    assert len(set(a)) < 20                                                    # some commands were lost
    assert make_policy(("delay", 1, 0.0, "expert", 0.0)).name == "expert_eps0+delay1"


def test_script_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("MUJOCO_GL", "egl")
    out = tmp_path / "ad"
    args = ["--world-model", "oracle", "--expert-eps", "0", "0.5", "--seeds", "2", "--horizon", "12",
            "--delays", "0", "2", "--bootstrap", "0", "--quiet", "--out-dir", str(out)]
    assert ad.main(args) == 0
    cmp = json.loads((out / "action_delay.json").read_text())
    assert set(cmp["delays"]) == {"0", "2"} and cmp["base_divisor"] == 0
    assert cmp["delays"]["0"]["physics_vs_base"]["spearman"] == 1.0
    assert cmp["delays"]["2"]["delay_seconds"] == pytest.approx(0.04)
    d2 = json.loads((out / "delay_2.json").read_text())
    assert d2["summary"]["action_delay"] == {"steps": 2, "seconds": 0.04, "drop": 0.0}
    assert all(r["policy"].endswith("+delay2") for r in d2["policies"])
    from modo_sim.bench.fidelity import run_benchmark
    plain = run_benchmark("oracle", expert_eps=[0, 0.5], seeds=2, horizon=12, bootstrap=0, verbose=False)
    d0 = json.loads((out / "delay_0.json").read_text())
    key = lambda r: r["policy"]  # noqa: E731
    for a, b in zip(sorted(plain["policies"], key=key), sorted(d0["policies"], key=key)):
        assert a["gt_final_coverage_per_seed"] == b["gt_final_coverage_per_seed"]
        assert a["wm_final_coverage_per_seed"] == b["wm_final_coverage_per_seed"]


def test_lost_command_in_delta_mode_means_no_motion():
    """Follow-up of #463 review: in delta mode a lost command applies a zero delta, not the previous delta."""
    env = gym.make("ModoPushT-v0", obs_mode="state", action_mode="delta", action_drop=0.5)
    env.reset(seed=11)
    u = env.unwrapped
    applied = []
    for a in ACTS:
        env.step(a)
        applied.append(u._last_applied.copy())
        assert np.array_equal(applied[-1], np.zeros(2, np.float32)) or np.array_equal(applied[-1], a)
    applied = np.array(applied)
    zero_rows = np.all(applied == 0, axis=1)
    assert zero_rows.any() and (~zero_rows).any()             # some commands were lost, others applied as sent
    np.testing.assert_array_equal(applied[~zero_rows], ACTS[~zero_rows])
    # position mode still keeps the current target
    pos = gym.make("ModoPushT-v0", obs_mode="state", action_mode="position", action_drop=0.5)
    pos.reset(seed=11)
    held = []
    for a in ACTS:
        pos.step(a)
        held.append(pos.unwrapped._last_applied.copy())
    held = np.array(held)
    assert all(np.array_equal(h, a) or np.array_equal(h, held[i - 1]) for i, (h, a) in enumerate(zip(held, ACTS)) if i)

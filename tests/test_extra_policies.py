# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Scheduled-noise expert and shooting MPC: schedules, determinism, make_policy, and the mixed-large track."""

import numpy as np
import pytest

from modo_sim import cli
from modo_sim.bench.extra_policies import SCHEDULES, ScheduledExpertPolicy, ShootingMPCPolicy, schedule_eps
from modo_sim.bench.fidelity import clone_policy, make_policy, run_benchmark, run_ground_truth


def test_schedules():
    assert schedule_eps("ramp", 1.0, 0) == 0.0 and schedule_eps("ramp", 1.0, 150) == 1.0
    assert schedule_eps("decay", 0.8, 0) == 0.8 and schedule_eps("decay", 0.8, 200) == 0.0
    assert [schedule_eps("burst", 1.0, t) for t in (49, 50, 99, 100)] == [0.0, 1.0, 1.0, 0.0]
    assert [schedule_eps("late", 0.5, t) for t in (74, 75)] == [0.0, 0.5]
    with pytest.raises(ValueError):
        schedule_eps("sideways", 1.0, 0)


def test_make_policy_builds_the_new_families():
    s = make_policy(("sched", "burst", 1.0))
    m = make_policy(("mpc", 8, 6))
    assert isinstance(s, ScheduledExpertPolicy) and s.name == "sched_burst1"
    assert isinstance(m, ShootingMPCPolicy) and m.name == "mpc_n8_h6"
    assert {make_policy(("sched", k, 1.0)).name for k in SCHEDULES} == {f"sched_{k}1" for k in SCHEDULES}


@pytest.mark.parametrize("spec", [("mpc", 8, 6), ("sched", "ramp", 1.0)])
def test_new_policies_are_deterministic_for_a_seed(spec):
    runs = [run_ground_truth(make_policy(spec), seed, 12, 1)[0] for seed in (200000, 200000, 200001)]
    assert np.array_equal(runs[0], runs[1])
    assert not np.array_equal(runs[0], runs[2])


def test_mpc_actions_are_valid_positions():
    pol = make_policy(("mpc", 8, 6))
    states = run_ground_truth(make_policy(("hold",)), 200000, 1, 1)[0]
    pol.reset(200000)
    for _ in range(6):
        a = pol([states[0]])
        assert a.shape == (2,) and np.all(np.abs(a) <= 1)


def test_mixed_large_track_has_20_policies_in_4_families():
    t = cli.TRACKS["mixed-large"]
    specs = [("dp", s) for s in t["steps"]] + [("expert", e) for e in t["expert_eps"]] + list(t["extra"])
    assert len(specs) + 2 >= 20  # + random, hold
    assert {s[0] for s in specs} == {"dp", "expert", "sched", "mpc"}
    assert set(t["steps"]) <= set(cli.TRACKS["gpu"]["steps"])  # checkpoints exist in the kit
    names = [make_policy(s).name for s in specs if s[0] != "dp"]
    assert len(names) == len(set(names))


def test_run_benchmark_runs_extra_specs():
    r = run_benchmark("oracle", extra_specs=[("mpc", 8, 4), ("sched", "late", 1.0)], references=False,
                      seeds=1, horizon=6, bootstrap=0)
    assert [p["policy"] for p in r["policies"]] == ["mpc_n8_h4", "sched_late1"]


@pytest.mark.parametrize("spec", [("sched", "burst", 1.0), ("mpc", 8, 6)])
def test_batch_clones_are_independent(spec):
    """--batch runs one clone per start state side by side; a clone must not share planner state."""
    states = run_ground_truth(make_policy(("hold",)), 200000, 1, 1)[0]
    alone = make_policy(spec)
    alone.reset(200000)
    want = [alone([states[0]]) for _ in range(8)]
    a = make_policy(spec)
    b = clone_policy(spec, a)
    a.reset(200000)
    b.reset(200001)
    got = []
    for _ in range(8):
        got.append(a([states[0]]))
        b([states[0]])
    assert b is not a
    np.testing.assert_array_equal(np.array(got), np.array(want))

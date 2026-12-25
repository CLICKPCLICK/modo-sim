# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Chaos map: the unperturbed copy is the ordinary episode, and a moved block changes the start state."""

import importlib.util
from pathlib import Path

import numpy as np

from modo_sim.bench.fidelity import make_policy, run_ground_truth

_spec = importlib.util.spec_from_file_location("chaos_map", Path(__file__).parents[1] / "benchmarks/chaos_map.py")
chaos = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(chaos)


def test_unperturbed_copy_is_the_ground_truth_episode():
    cov = chaos.run_copy(make_policy(("chase", 0.0)), 200_000, 20, np.zeros(3))
    gt = run_ground_truth(make_policy(("chase", 0.0)), 200_000, 20, 4)[4][-1]
    assert abs(cov - gt) < 1e-9


def test_offsets_are_small_and_start_with_zero():
    o = chaos.offsets(200_000, 8, 5e-4, 0.1)
    assert o.shape == (9, 3) and np.all(o[0] == 0)
    assert np.all(np.hypot(o[1:, 0], o[1:, 1]) <= 5e-4) and np.all(np.abs(o[1:, 2]) <= np.deg2rad(0.1))


def test_planner_plans_on_the_task_scene():
    assert chaos._planner_scene("ModoPushT-v0") is None          # default Push-T scene, as before
    assert str(chaos._planner_scene("ModoPushL-v0")).endswith("push_l.xml")

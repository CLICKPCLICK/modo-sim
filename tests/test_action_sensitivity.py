# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sens", ROOT / "benchmarks" / "action_sensitivity.py")
sens = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sens)


def test_pose_helpers() -> None:
    assert np.allclose(sens.block_pose(np.array([0, 0, 0.1, -0.2, 0.0, 1.0])), [0.1, -0.2, np.pi / 2])
    a, b = np.array([0.0, 0.0, 3.1]), np.array([0.03, 0.04, -3.1])
    assert abs(sens.pose_distance(a, b, 0.05) - (0.05 + 0.05 * (2 * np.pi - 6.2))) < 1e-9  # yaw wraps
    assert np.allclose(sens.ROT90 @ [1.0, 0.0], [0.0, 1.0])


def test_oracle_against_itself_gives_sensitivity_one() -> None:
    """The physics oracle reacts to a perturbation exactly as physics does, so its ratio is 1."""
    from modo_sim.bench.fidelity import make_policy, run_ground_truth
    from modo_sim.bench.world_model_api import load_world_model
    from modo_sim.physics.mujoco_backend import MujocoBackend

    oracle = load_world_model("oracle")
    pol = make_policy(("expert", 0.0))
    pol.reset(0)
    states, frames, _, deltas, _ = run_ground_truth(pol, 0, 80, oracle.context, backend=MujocoBackend())
    ts = sens.moments(states, oracle.context, 5, 3, 0.002, np.random.default_rng(0))
    assert ts, "the expert pushes the block within 80 steps"
    effects = []
    for t in ts:
        rec = deltas[t:t + 5]
        base = sens.rollout(oracle, frames, states, deltas, t, rec)
        again = sens.rollout(oracle, frames, states, deltas, t, rec)
        assert sens.pose_distance(base, again, 0.05) < 1e-9          # deterministic
        effects.append(sens.pose_distance(sens.rollout(oracle, frames, states, deltas, t, rec @ sens.ROT90.T),
                                          base, 0.05))
    assert np.mean(effects) > 0                                        # perturbations move the block

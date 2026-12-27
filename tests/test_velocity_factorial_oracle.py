# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""``oracle-velocity:{none,pusher,block,both}``: the four cells of the velocity 2 x 2 (issue #374)."""
import numpy as np
import pytest
import torch

from modo_sim.bench.policies import make_policy
from modo_sim.bench.protocol import run_ground_truth, run_imagined
from modo_sim.bench.world_model_api import PartVelocityOracle, load_world_model
from modo_sim.neural.world_model import pose_to_state
from modo_sim.physics.mujoco_backend import MujocoBackend


@pytest.fixture(scope="module")
def bc(tmp_path_factory):
    """A tiny BC policy with random weights: it reads all 11 state numbers, velocities included."""
    from modo_sim.policies.bc import MLPPolicy

    torch.manual_seed(3)
    p = tmp_path_factory.mktemp("bc") / "bc_tiny.pt"
    torch.save({"state_dict": MLPPolicy(11, 2).state_dict(), "chunk": 1, "execute": 1}, p)
    return ("bc", str(p))


def _imagine(spec, policy_spec, seed=200_000, horizon=25):
    backend, wm = MujocoBackend(), load_world_model(spec)
    pol = make_policy(policy_spec)
    s, f, a, d, _ = run_ground_truth(pol, seed, horizon, wm.context, True, backend, n_frames=wm.context)
    poses, _ = run_imagined(make_policy(policy_spec), wm, s, f, a, seed, horizon, backend, gt_deltas=d, in_step=True)
    return poses


def test_velocity_parts_mix_true_and_finite_difference():
    wm = load_world_model("oracle-velocity:pusher")
    assert isinstance(wm, PartVelocityOracle) and wm.predicts_velocity and not getattr(wm, "true_velocity", False)
    backend = MujocoBackend()
    s, *_ = run_ground_truth(make_policy(("expert", 0.0)), 200_001, 3, wm.context, True, backend, n_frames=wm.context)
    vels = {}
    for part in PartVelocityOracle.PARTS:
        o = PartVelocityOracle(part=part)
        o.reset(None, None, s)
        o.step(np.array([0.5, -0.3], np.float32))
        o.step(np.array([0.2, 0.4], np.float32))
        st = o.full_state()
        true_v = st[[2, 3, 8, 9, 10]]
        fd = pose_to_state(np.stack([o._prev, o._last]), o.b.dt * 10)[-1][[2, 3, 8, 9, 10]]
        vels[part] = (o.velocity(), true_v, fd)
    v, t, fd = vels["none"]
    assert np.array_equal(v, fd)
    v, t, fd = vels["both"]
    assert np.array_equal(v, t)
    v, t, fd = vels["pusher"]
    assert np.array_equal(v[:2], t[:2]) and np.array_equal(v[2:], fd[2:])
    v, t, fd = vels["block"]
    assert np.array_equal(v[:2], fd[:2]) and np.array_equal(v[2:], t[2:])
    assert not np.allclose(vels["both"][1][:2], vels["both"][2][:2])        # the two velocity sources differ
    with pytest.raises(ValueError, match="unknown velocity part"):
        load_world_model("oracle-velocity:wheels")


def test_none_is_the_benchmark_oracle_and_both_the_true_velocity_oracle(bc):
    none, diff = _imagine("oracle-velocity:none", bc), _imagine("oracle", bc)
    assert np.array_equal(none, diff)                                     # the finite-difference cell is "oracle"
    both, true = _imagine("oracle-velocity:both", bc), _imagine("oracle-true-velocity", bc)
    np.testing.assert_allclose(both, true, atol=1e-4)                     # same velocities, other code path
    pusher = _imagine("oracle-velocity:pusher", bc)
    assert not np.allclose(pusher, none)                                  # a velocity-reading policy notices


def test_batch_path_gives_the_same_episodes(bc):
    from modo_sim.bench import fidelity as fb

    cfg = {"seeds": 2, "first_seed": 200_000, "horizon": 12, "matched": True, "in_step": True,
           "env_id": "ModoPushT-v0", "velocity": "diff", "world_model": "oracle-velocity:block", "gt_cache": None}
    single = fb.evaluate_policy(bc, {**cfg, "batch": False})
    batched = fb.evaluate_policy(bc, {**cfg, "batch": True})
    assert single["wm_final_coverage_per_seed"] == batched["wm_final_coverage_per_seed"]


# --- benchmarks/velocity_factorial.py -------------------------------------------------------------------------------

def _vf():
    import importlib.util
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "benchmarks" / "velocity_factorial.py"
    spec = importlib.util.spec_from_file_location("velocity_factorial", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_factorial_effects_from_four_cells():
    vf = _vf()
    v = {("true", "true"): 0.9, ("true", "fd"): 0.6, ("fd", "true"): 0.5, ("fd", "fd"): 0.4}
    e = vf.effects({c: {"kappa": x, "false_fail_rate": 1 - x} for c, x in v.items()})["kappa"]
    assert e["pusher"] == pytest.approx(((0.9 - 0.5) + (0.6 - 0.4)) / 2)
    assert e["block"] == pytest.approx(((0.9 - 0.6) + (0.5 - 0.4)) / 2)
    assert e["interaction"] == pytest.approx((0.9 - 0.5) - (0.6 - 0.4))
    two = vf.effects({("true", "fd"): {"kappa": 0.6, "false_fail_rate": 0.4},
                      ("fd", "fd"): {"kappa": 0.4, "false_fail_rate": 0.6}})
    assert two["kappa"] == {"pusher (block fd)": pytest.approx(0.2)}


def test_cells_must_share_the_physics_episodes():
    vf = _vf()
    row = {"policy": "p", "gt_final_coverage_per_seed": [0.1, 0.9], "wm_final_coverage_per_seed": [0.2, 0.8]}
    other = {**row, "gt_final_coverage_per_seed": [0.1, 0.8]}
    with pytest.raises(ValueError, match="not the same episodes"):
        vf.aligned({("true", "fd"): [row], ("fd", "fd"): [other]})
    with pytest.raises(ValueError, match="levels"):
        vf._parse_cell("oracle:yes:fd=a.json")


def test_reproduces_the_stored_pusher_velocity_comparison():
    """On the stored strictly paired oracle runs (91d controller, 92a finite differences) the pusher's simple effect
    is the kappa change that ``velocity_channel_comparison.json`` holds."""
    import json

    vf = _vf()
    stored = json.loads((vf.RESULTS / "analysis" / "velocity_channel_comparison.json").read_text())
    pair = stored["pairs"]["physics oracle"]
    res = vf.analyse({"oracle": {("true", "fd"): "push_t/" + pair["controller"]["file"],
                                 ("fd", "fd"): "push_t/" + pair["finite_difference"]["file"]}}, resamples=20)
    e = res["models"]["oracle"]["all_policies"]
    assert e["effects"]["kappa"]["pusher (block fd)"]["value"] == pytest.approx(pair["kappa_change"])
    assert e["cells"]["pusher_fd__block_fd"]["false_fail_rate"] == pytest.approx(pair["finite_difference"]["false_fail_rate"])
    assert e["effects"]["kappa"]["pusher (block fd)"]["n_resamples"] == 20

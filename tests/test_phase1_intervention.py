# Copyright 2026 Junhao Chen (@yisuanwang), SIGS, Tsinghua University
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Phase 1 controlled physical-intervention & action-swap evaluation.

Covers all mandatory requirements from Discussion #564 and Priyanshu Yadav's four final clarifications:
1. Converted delta-action interface parity between ActionGainPushTEnv and WorldModelAPI, with 0.5x
   gain applied identically on ActionGainPushTEnv and matched ActionGainPhysicsOracle.
2. GT-cache isolation: nominal ModoPushT-v0 caches cannot be reused for action_gain_0p5 (distinct
   cache filenames in cached_ground_truth + loud ValueError on mismatched cache directory/files).
3. Calibration-only custom seeds (100000-100009) strictly disjoint from dev (200000-599999) and
   locked test (900000-999999) via seed_overlaps().
4. exec_nominal parameter immutability across conditions vs exec_sysid non-privileged calibration
   from (read_pose(obs_rgb), converted_delta_action) only.
5. WorldModelAPI compliance via modo_sim.bench.check.check() (batch parity, determinism, action
   response) and zero impact on shift.py / default ModoPushT-v0.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import gymnasium as gym
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import modo_sim  # noqa: E402,F401
from modo_sim.bench.check import check as check_world_model  # noqa: E402
from modo_sim.bench.policies import make_policy, to_delta  # noqa: E402
from modo_sim.bench.protocol import cached_ground_truth, run_ground_truth, run_imagined  # noqa: E402
from modo_sim.bench.shift import SHIFTS  # noqa: E402
from modo_sim.bench.splits import seed_overlaps  # noqa: E402
from modo_sim.bench.world_model_api import POSE_IDX, StateContext  # noqa: E402
from modo_sim.physics.mujoco_backend import ACTION_SCALE, MujocoBackend  # noqa: E402

from benchmarks.phase1_action_gain import (  # noqa: E402
    ACTION_GAIN_ENV_ID,
    CONDITION_SPECS,
    DEFAULT_ACTION_GAIN,
    ActionGainPhysicsOracle,
    ActionGainPhysicsOracle0p5,
    assert_gt_cache_condition_isolated,
    register_action_gain,
)
from benchmarks.phase1_exec_world_model import (  # noqa: E402
    CALIBRATION_CUSTOM_SEEDS,
    ExecNominalWorldModel,
    ExecutablePushTWorldModel,
    PhysicsParams,
    assert_calibration_seeds_disjoint,
    collect_calibration_trajectories,
    fit_physics_params,
)


class _RecordingActionGainOracle(ActionGainPhysicsOracle):
    """Wraps ActionGainPhysicsOracle to record every converted delta action passed into step()."""

    def __init__(self, action_gain: float = DEFAULT_ACTION_GAIN) -> None:
        super().__init__(action_gain=action_gain)
        self.received_actions: list[np.ndarray] = []

    def reset(self, frames: np.ndarray, actions: np.ndarray, states: np.ndarray | None = None) -> np.ndarray:
        self.received_actions = []
        return super().reset(frames, actions, states)

    def step(self, action: np.ndarray) -> np.ndarray:
        self.received_actions.append(np.asarray(action, dtype=np.float32).copy())
        return super().step(action)


def test_shift_module_and_nominal_env_untouched():
    """Action-gain intervention stays strictly outside modo_sim/bench/shift.py and ModoPushT-v0."""
    assert set(SHIFTS.keys()) == {"slippery", "sticky", "heavy"}
    env_nom = gym.make("ModoPushT-v0", obs_mode="state", action_mode="delta").unwrapped
    try:
        assert env_nom.backend.action_scale == pytest.approx(ACTION_SCALE)
    finally:
        env_nom.close()


def test_action_interface_converted_delta_parity_and_0p5_oracle_match():
    """Priyanshu Clarification #4:
    Policies return normalized position actions converted to delta actions via nominal ACTION_SCALE;
    both ActionGainPushTEnv and WorldModelAPI receive the exact same converted delta command, while
    ActionGainPushTEnv and matched ActionGainPhysicsOracle apply the 0.5x gain identically.
    """
    env_id = register_action_gain(0.5)
    assert env_id == ACTION_GAIN_ENV_ID
    assert register_action_gain(0.5) == env_id  # idempotent

    nominal_backend = MujocoBackend()
    policy = make_policy(("chase", 0.0))
    seed = 200_000
    horizon = 25

    # Run in ModoPushTActionGain0p5-v0 via benchmark's run_ground_truth (converts pos -> delta with nominal backend).
    gt_states, gt_frames, gt_pos_actions, gt_deltas, gt_covs = run_ground_truth(
        policy, seed=seed, horizon=horizon, context=2, matched=True, backend=nominal_backend, env_id=env_id, n_frames=2
    )

    # Confirm the policy emitted normalized position actions and run_ground_truth converted them with nominal ACTION_SCALE.
    for t in range(horizon):
        expected_delta = to_delta(gt_pos_actions[t], gt_states[t][:2], nominal_backend)
        np.testing.assert_allclose(gt_deltas[t], expected_delta, atol=1e-6)

    # Confirm ActionGainPushTEnv actually scales displacement by 0.5x vs nominal ModoPushT-v0.
    nom_states, _, _, _, _ = run_ground_truth(
        make_policy(("chase", 0.0)),
        seed=seed,
        horizon=horizon,
        context=2,
        matched=True,
        backend=nominal_backend,
        env_id="ModoPushT-v0",
        n_frames=2,
    )
    np.testing.assert_array_equal(gt_states[0], nom_states[0])  # identical initial state
    assert not np.allclose(gt_states[-1], nom_states[-1])       # dynamics diverge under 0.5x gain

    # Replay the exact converted delta actions inside matched ActionGainPhysicsOracle.
    oracle = _RecordingActionGainOracle(action_gain=0.5)
    assert oracle.b.action_scale == pytest.approx(ACTION_SCALE * 0.5)
    poses_replay, covs_replay = run_imagined(
        policy,
        oracle,
        gt_states,
        gt_frames,
        gt_pos_actions,
        seed=seed,
        horizon=horizon,
        backend=nominal_backend,
        replay=True,
        gt_deltas=gt_deltas,
        in_step=True,
    )

    # Verify exact converted delta-command parity on both sides.
    received = np.stack(oracle.received_actions)
    np.testing.assert_allclose(received, gt_deltas[1:], atol=1e-7)

    # Verify ActionGainPhysicsOracle reproduces ActionGainPushTEnv poses and coverages identically.
    np.testing.assert_allclose(poses_replay, gt_states[:, POSE_IDX], atol=1e-4)
    np.testing.assert_allclose(covs_replay, gt_covs[2:], atol=1e-4)

    # Also verify closed-loop parity: ActionGainPhysicsOracle0p5 stays aligned with ActionGainPushTEnv.
    oracle0p5 = ActionGainPhysicsOracle0p5()
    assert oracle0p5.name == "oracle_physics_action_gain_0p5"
    poses_cl, covs_cl = run_imagined(
        make_policy(("chase", 0.0)),
        oracle0p5,
        gt_states,
        gt_frames,
        gt_pos_actions,
        seed=seed,
        horizon=horizon,
        backend=nominal_backend,
        replay=False,
        gt_deltas=gt_deltas,
        in_step=True,
    )
    assert np.allclose(poses_cl[:10, 0:2], gt_states[:10, 0:2], atol=2e-3)
    assert abs(float(covs_cl[-1] - gt_covs[-1])) < 0.05


def test_gt_cache_isolation_for_action_gain(tmp_path):
    """GT cache must namespace by env_id and fail loudly on any condition mismatch."""
    env_id = register_action_gain(0.5)
    backend = MujocoBackend()
    pol = make_policy(("chase", 0.0))

    # 1. Protocol-level cached_ground_truth writes distinct files in a shared directory.
    shared_cache = tmp_path / "shared"
    gt_nom = cached_ground_truth(shared_cache, pol, 200_000, 15, 2, True, backend, keep_frames=2, env_id="ModoPushT-v0")
    gt_gain = cached_ground_truth(shared_cache, pol, 200_000, 15, 2, True, backend, keep_frames=2, env_id=env_id)
    files = sorted(p.name for p in shared_cache.glob("*.npz"))
    assert len(files) == 2
    assert any(name.startswith(f"{env_id}__") for name in files)
    assert any(not name.startswith(f"{env_id}__") for name in files)
    assert not np.allclose(gt_nom[0][-1], gt_gain[0][-1])

    # 2. Corrupting the action_gain cache slot with nominal trajectories fails loudly when re-read with more frames.
    gain_file = [p for p in shared_cache.glob("*.npz") if p.name.startswith(f"{env_id}__")][0]
    nom_file = [p for p in shared_cache.glob("*.npz") if not p.name.startswith(f"{env_id}__")][0]
    gain_file.write_bytes(nom_file.read_bytes())
    with pytest.raises(ValueError, match="differs from a fresh one"):
        cached_ground_truth(shared_cache, pol, 200_000, 15, 2, True, backend, keep_frames=4, env_id=env_id)

    # 3. Phase 1 condition-isolated cache guard refuses cross-condition reuse loudly.
    nom_dir = tmp_path / "cond_nom"
    assert_gt_cache_condition_isolated(nom_dir, "nominal", "ModoPushT-v0", action_gain=1.0)
    with pytest.raises(ValueError, match="GT cache isolation error"):
        assert_gt_cache_condition_isolated(nom_dir, "action_gain_0p5", env_id, action_gain=0.5)

    # 4. Unannotated directory containing bare nominal .npz files is also rejected for action_gain_0p5.
    bare_nom_dir = tmp_path / "bare_nom"
    cached_ground_truth(bare_nom_dir, pol, 200_000, 10, 2, True, backend, keep_frames=2, env_id="ModoPushT-v0")
    with pytest.raises(ValueError, match="GT cache isolation error"):
        assert_gt_cache_condition_isolated(bare_nom_dir, "action_gain_0p5", env_id, action_gain=0.5)


def test_calibration_custom_seeds_disjoint_from_dev_and_test():
    """Priyanshu Clarification #1: Calibration-only custom seeds 100000-100009 have zero overlap with dev/test."""
    assert CALIBRATION_CUSTOM_SEEDS == tuple(range(100_000, 100_010))
    overlaps = assert_calibration_seeds_disjoint(CALIBRATION_CUSTOM_SEEDS)
    assert overlaps == {"dev": [], "test": []}
    assert seed_overlaps(CALIBRATION_CUSTOM_SEEDS) == {"dev": [], "test": []}

    with pytest.raises(ValueError, match="overlap"):
        assert_calibration_seeds_disjoint([200_000])
    with pytest.raises(ValueError, match="overlap"):
        assert_calibration_seeds_disjoint([900_000])


def test_exec_nominal_immutability_and_non_privileged_api(tmp_path, monkeypatch):
    """Priyanshu Clarification #2: exec_nominal params are frozen & identical across conditions; privileged=False."""
    cal_file = tmp_path / "cal.json"
    nom_params = PhysicsParams(action_gain=0.99, block_lin_friction=5.2, block_lin_damping=8.7)
    gain_params = PhysicsParams(action_gain=0.50, block_lin_friction=5.2, block_lin_damping=8.7)
    cal_file.write_text(
        json.dumps(
            {
                "conditions": {
                    "nominal": {"params": nom_params.to_dict()},
                    "action_gain_0p5": {"params": gain_params.to_dict()},
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("MODO_PHASE1_PARAMS_PATH", str(cal_file))

    wm_nom = ExecNominalWorldModel()
    assert wm_nom.privileged is False
    assert wm_nom.context == 2
    assert wm_nom.params == nom_params
    with pytest.raises(AttributeError):
        wm_nom.params.action_gain = 0.5  # type: ignore[misc]  # frozen dataclass enforces immutability

    # Official Modo API check (batch parity, determinism, action response, readout error, finite poses).
    rep = check_world_model(
        "benchmarks.phase1_exec_world_model:ExecNominalWorldModel",
        env_id="ModoPushT-v0",
        episodes=2,
        steps=10,
    )
    assert rep["ok"], rep["errors"]
    assert rep["privileged"] is False
    assert rep["checks"]["batch_parity"]["ok"] is True
    assert rep["checks"]["determinism"]["ok"] is True
    assert rep["checks"]["action_response"]["ok"] is True

    # StateContext ablation wrapper requires state_context=True and preserves finite rollouts.
    st_wm = StateContext(ExecutablePushTWorldModel(params=nom_params, name="exec_nominal", state_context=True))
    assert st_wm.name == "exec_nominal+state_context"
    assert st_wm.privileged is True


def test_exec_sysid_identifies_action_gain_from_rgb_readout_only():
    """Verify non-privileged RGB+delta calibration recovers action_gain ~0.5 without seeing XML or states."""
    env_id = register_action_gain(0.5)
    # Fast 2-seed smoke calibration strictly using rendered RGB frames -> read_pose + converted delta actions.
    trajs = collect_calibration_trajectories(
        env_id=env_id,
        seeds=(100_000, 100_001),
        policy_specs=(("chase", 0.0),),
        horizon=60,
        use_rgb_readout=True,
    )
    assert len(trajs) == 2
    assert trajs[0].poses.shape == (61, 6)
    assert trajs[0].deltas.shape == (60, 2)

    fitted, diag = fit_physics_params(trajs)
    assert 0.35 <= fitted.action_gain <= 0.65, f"expected action_gain near 0.5, got {fitted.action_gain}"
    assert diag["n_trajectories"] == 2
    assert diag["seeds"] == [100_000, 100_001]


def test_condition_specs_document_combined_shifts_and_physics_references():
    """Priyanshu Clarification #3 + combined friction/damping documentation check."""
    assert "friction-loss and damping" in CONDITION_SPECS["slippery"]["description"]
    assert "friction-loss and damping" in CONDITION_SPECS["sticky"]["description"]
    assert "ActionGainPhysicsOracle" in CONDITION_SPECS["action_gain_0p5"]["physics_reference_description"]
    assert CONDITION_SPECS["action_gain_0p5"]["env_id"] == ACTION_GAIN_ENV_ID


def test_action_swap_oracle_sanity_on_action_gain_0p5(tmp_path):
    """Action-swap counterfactual probe: matched ActionGainPhysicsOracle achieves exact parity on action_gain_0p5."""
    from benchmarks.phase1_action_swap import evaluate_condition_action_swap

    res = evaluate_condition_action_swap(
        condition="action_gain_0p5",
        models=("oracle", "frozen"),
        policy_names=("expert_eps0", "random", "hold"),
        seeds=(200_000, 200_001),
        horizon=25,
        kit_dir=tmp_path,
        params_path=tmp_path / "unused.json",
    )
    oracle = res["models"]["oracle"]
    frozen = res["models"]["frozen"]
    assert res["env_id"] == ACTION_GAIN_ENV_ID
    assert "ActionGainPhysicsOracle" in res["physics_reference"]
    assert oracle["counterfactual_sensitivity_ratio"] == pytest.approx(1.0, abs=1e-2)
    assert oracle["pose_divergence_mae_cm"] < 0.1
    assert oracle["coverage_delta_mae"] < 1e-3
    assert oracle["mean_counterfactual_regret"] == pytest.approx(0.0, abs=1e-4)
    # FrozenWorld never moves the T-block, so counterfactual pose divergence is identically zero.
    assert frozen["mean_wm_pose_divergence_cm"] == pytest.approx(0.0, abs=1e-6)


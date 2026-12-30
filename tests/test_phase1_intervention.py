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
from modo_sim.bench.verify import verify as verify_fidelity_result  # noqa: E402
from modo_sim.bench.world_model_api import POSE_IDX, StateContext  # noqa: E402
from modo_sim.physics.mujoco_backend import ACTION_SCALE, MujocoBackend  # noqa: E402

from benchmarks.phase1_action_gain import (  # noqa: E402
    ACTION_GAIN_ENV_ID,
    CONDITION_SPECS,
    DEFAULT_ACTION_GAIN,
    ActionGainPhysicsOracle,
    ActionGainPhysicsOracle0p5,
    assert_gt_cache_condition_isolated,
    dumps_strict_json,
    register_action_gain,
)
from benchmarks.phase1_exec_world_model import (  # noqa: E402
    CALIBRATION_CUSTOM_SEEDS,
    DEFAULT_CALIBRATED_PARAMS_PATH,
    ExecNominalWorldModel,
    ExecutablePushTWorldModel,
    PhysicsParams,
    assert_calibration_seeds_disjoint,
    collect_calibration_trajectories,
    compute_calibration_fingerprint,
    evaluate_heldout_calibration_validation,
    fit_physics_params,
    validate_calibration_artifact,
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
    assert res["shared_context"] == 2
    assert res["per_model_context"] == {"oracle": 2, "frozen": 2}


def test_calibration_fingerprint_rejects_stale_or_mismatched_cache(tmp_path):
    """Review #1: run_calibration() validates calibration_fingerprint and refuses stale/mismatched caches."""
    from benchmarks.phase1_intervention_ranking import run_calibration

    fp_a, _ = compute_calibration_fingerprint()
    fp_b, _ = compute_calibration_fingerprint(horizon=149)
    assert fp_a != fp_b

    cal_path = tmp_path / "calibrated_params.json"
    # Missing fingerprint must fail loudly.
    cal_path.write_text(json.dumps({"conditions": {"nominal": {"params": PhysicsParams().to_dict()}}}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing 'calibration_fingerprint'"):
        run_calibration(cal_path, conditions=("nominal",), force=False)

    # Mismatched fingerprint must fail loudly.
    cal_path.write_text(
        json.dumps(
            {
                "calibration_fingerprint": "0" * 64,
                "conditions": {"nominal": {"params": PhysicsParams().to_dict()}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Stale or mismatched calibration artifact"):
        run_calibration(cal_path, conditions=("nominal",), force=False)

    # Matching fingerprint with intact params_sha256 reuses cleanly without re-running calibration.
    valid_params = PhysicsParams()
    valid_payload = {
        "calibration_fingerprint": fp_a,
        "conditions": {
            "nominal": {"params": valid_params.to_dict(), "diagnostics": {"params_sha256": valid_params.sha256()}}
        },
    }
    cal_path.write_text(dumps_strict_json(valid_payload), encoding="utf-8")
    loaded = run_calibration(cal_path, conditions=("nominal",), force=False)
    assert loaded["calibration_fingerprint"] == fp_a


def test_calibration_artifact_rejects_modified_params_or_tampered_sha256(tmp_path):
    """validate_calibration_artifact() recomputes each condition's params_sha256 and rejects modified artifacts."""
    from benchmarks.phase1_action_swap import resolve_and_validate_calibration_path
    from benchmarks.phase1_intervention_ranking import run_calibration

    fp, _ = compute_calibration_fingerprint()
    nom_params = PhysicsParams(action_gain=1.0, block_lin_friction=5.5)
    slip_params = PhysicsParams(action_gain=0.98, block_lin_friction=1.2)

    def _valid_artifact() -> dict[str, object]:
        return {
            "calibration_fingerprint": fp,
            "conditions": {
                "nominal": {
                    "params": nom_params.to_dict(),
                    "diagnostics": {"params_sha256": nom_params.sha256()},
                },
                "slippery": {
                    "params": slip_params.to_dict(),
                    "diagnostics": {"params_sha256": slip_params.sha256()},
                },
            },
        }

    # Baseline intact artifact passes validation.
    validate_calibration_artifact(_valid_artifact(), fp, required_conditions=("nominal", "slippery"))

    # 1. Mutating a parameter without updating params_sha256 fails loudly (even for non-required conditions).
    mutated = _valid_artifact()
    mutated["conditions"]["slippery"]["params"]["block_lin_friction"] = 9.9  # type: ignore[index]
    with pytest.raises(ValueError, match="mismatched params_sha256"):
        validate_calibration_artifact(mutated, fp, required_conditions=("nominal",))

    cal_path = tmp_path / "calibrated_params.json"
    cal_path.write_text(dumps_strict_json(mutated), encoding="utf-8")
    with pytest.raises(ValueError, match="mismatched params_sha256"):
        run_calibration(cal_path, conditions=("nominal",), force=False)
    with pytest.raises(ValueError, match="mismatched params_sha256"):
        resolve_and_validate_calibration_path(tmp_path, cal_path, conditions=("nominal",), models=("exec_nominal",))

    # 2. Tampering with stored params_sha256 while leaving params untouched fails loudly.
    tampered_hash = _valid_artifact()
    tampered_hash["conditions"]["nominal"]["diagnostics"]["params_sha256"] = "0" * 64  # type: ignore[index]
    with pytest.raises(ValueError, match="mismatched params_sha256"):
        validate_calibration_artifact(tampered_hash, fp, required_conditions=("nominal",))

    # 3. Missing diagnostics.params_sha256 fails loudly.
    missing_hash = _valid_artifact()
    del missing_hash["conditions"]["nominal"]["diagnostics"]["params_sha256"]  # type: ignore[index]
    with pytest.raises(ValueError, match="missing 'diagnostics.params_sha256'"):
        validate_calibration_artifact(missing_hash, fp, required_conditions=("nominal",))

    # 4. Malformed parameter keys or non-finite values fail with clean ValueError.
    extra_key = _valid_artifact()
    extra_key["conditions"]["nominal"]["params"]["unexpected"] = 1.0  # type: ignore[index]
    with pytest.raises(ValueError, match="invalid 'params' keys"):
        validate_calibration_artifact(extra_key, fp, required_conditions=("nominal",))

    bad_val = _valid_artifact()
    bad_val["conditions"]["nominal"]["params"]["action_gain"] = float("nan")  # type: ignore[index]
    with pytest.raises(ValueError, match="must be a finite number"):
        validate_calibration_artifact(bad_val, fp, required_conditions=("nominal",))

    # 5. Committed calibrated_params.json lives in research/results/phase1_intervention/ and passes validation.
    committed_path = ROOT / "research" / "results" / "phase1_intervention" / "calibrated_params.json"
    assert DEFAULT_CALIBRATED_PARAMS_PATH == committed_path
    if committed_path.exists():
        committed = json.loads(committed_path.read_text(encoding="utf-8"))
        validate_calibration_artifact(
            committed,
            committed["calibration_fingerprint"],
            required_conditions=tuple(committed["conditions"].keys()),
            source_label=str(committed_path),
        )


def test_condition_subset_execution_without_nominal(tmp_path, monkeypatch):
    """Review #2: subset runs excluding 'nominal' never raise KeyError on cal_data['conditions']['nominal']."""
    from benchmarks import phase1_intervention_ranking as pir

    assert pir.resolve_calibration_conditions(("slippery",), ("exec_nominal", "exec_sysid")) == ["nominal", "slippery"]
    assert pir.resolve_calibration_conditions(("slippery",), ("exec_nominal",)) == ["nominal"]
    assert pir.resolve_calibration_conditions(("slippery",), ("exec_sysid",)) == ["slippery"]
    assert pir.resolve_calibration_conditions(("slippery",), ("oracle", "frozen")) == []

    # Fast end-to-end subset check with mocked run_benchmark (no nominal condition selected).
    fp, fp_inputs = compute_calibration_fingerprint()
    cal_path = tmp_path / "calibrated_params.json"
    cal_payload = pir._calibration_header(fp, fp_inputs, {"dev": [], "test": []})
    cal_payload["conditions"]["nominal"] = {
        "params": PhysicsParams().to_dict(),
        "diagnostics": {"params_sha256": PhysicsParams().sha256()},
    }
    cal_path.write_text(dumps_strict_json(cal_payload), encoding="utf-8")

    fake_row = {
        "policy": "random",
        "gt_final_coverage": 0.1,
        "wm_final_coverage": 0.1,
        "gt_final_coverage_per_seed": [0.1],
        "wm_final_coverage_per_seed": [0.1],
    }

    def _fake_run_benchmark(wm_spec, **kwargs):
        return {
            "summary": {
                "world_model": str(wm_spec),
                "env_id": kwargs["env_id"],
                "protocol": "1.0",
                "protocol_version": "1.0",
                "n_policies": 1,
                "seeds": 1,
                "horizon": 10,
                "spearman": float("nan"),
                "pearson": float("nan"),
                "mmrv": 0.0,
                "mean_abs_gap": 0.0,
                "kendall_tau_b": float("nan"),
                "pairwise_agreement": float("nan"),
                "pairwise_agreement_tol0.02": float("nan"),
                "metrics_version": "v0.8.1: test",
                "core": {
                    "n_policies": 0,
                    "excluded": ["random"],
                    "spearman": float("nan"),
                    "kendall_tau_b": float("nan"),
                    "mmrv": float("nan"),
                    "pairwise_agreement": float("nan"),
                },
            },
            "policies": [dict(fake_row)],
        }

    fake_kit = tmp_path / "kit"
    (fake_kit / "policies").mkdir(parents=True)
    for s in (10000, 30000, 50000, 70000, 90000):
        (fake_kit / "policies" / f"dp_pusht_state_step{s}.pt").write_bytes(b"stub")
    (fake_kit / "config.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(pir, "download_kit", lambda *a, **kw: fake_kit)
    monkeypatch.setattr(pir, "run_benchmark", _fake_run_benchmark)

    # 1. Subset excluding nominal with exec_nominal works and reuses valid nominal calibration.
    out_a = tmp_path / "subset_exec"
    out_a.mkdir()
    (out_a / "calibrated_params.json").write_text(cal_path.read_text(encoding="utf-8"), encoding="utf-8")
    res_a = pir.run_suite(
        out_dir=out_a,
        conditions=("slippery",),
        models=("exec_nominal", "frozen"),
        seeds=1,
        horizon=10,
        include_state_ablation=False,
        bootstrap=0,
    )
    assert [r["condition"] for r in res_a["mixed"]["results"]] == ["slippery", "slippery"]

    # 2. Subset excluding nominal with oracle+frozen works without any calibration file at all.
    out_b = tmp_path / "subset_oracle_frozen"
    res_b = pir.run_suite(
        out_dir=out_b,
        conditions=("sticky",),
        models=("oracle", "frozen"),
        seeds=1,
        horizon=10,
        include_state_ablation=False,
        bootstrap=0,
    )
    assert [r["condition"] for r in res_b["mixed"]["results"]] == ["sticky", "sticky"]
    # Verify strict JSON output contains no literal NaN.
    frozen_txt = (out_b / "mixed" / "sticky__frozen.json").read_text(encoding="utf-8")
    assert "NaN" not in frozen_txt


def test_strict_json_compliance_and_committed_artifacts():
    """Review #3: strict allow_nan=False JSON everywhere; all committed Phase 1 artifacts have zero NaN/Inf and verify OK."""
    sample = dumps_strict_json({"nan": float("nan"), "inf": float("inf"), "ninf": -float("inf"), "ok": 1.25})
    assert "NaN" not in sample and "Infinity" not in sample
    assert json.loads(sample) == {"nan": None, "inf": None, "ninf": None, "ok": 1.25}

    def _reject_constant(token: str) -> None:
        raise ValueError(f"Non-standard JSON constant forbidden: {token}")

    results_root = ROOT / "research" / "results" / "phase1_intervention"
    if results_root.exists():
        json_files = sorted(results_root.rglob("*.json"))
        assert json_files, "Expected Phase 1 JSON artifacts under research/results/phase1_intervention/"
        for jf in json_files:
            data = json.loads(jf.read_text(encoding="utf-8"), parse_constant=_reject_constant)
            if jf.parent.name in ("mixed", "mixed_state_ablation"):
                errs = verify_fidelity_result(data)
                assert errs == [], f"modo-eval verify failed for {jf}: {errs}"


def test_markdown_summary_shows_kappa_ci95_and_ranking_only_for_action_gain_0p5():
    """Review points 3-4: show 95% CIs next to kappa and report ranking fidelity only when physics passes <=1/300."""
    from benchmarks.phase1_intervention_ranking import format_markdown_summary

    rows = [
        {
            "condition": "nominal",
            "model_key": "oracle",
            "spearman_core": 0.881,
            "spearman_all": 0.939,
            "mmrv_core": 0.016,
            "mean_abs_gap_all": 0.017,
            "verdict_kappa": 0.419,
            "verdict_kappa_ci95": [0.283, 0.577],
            "verdict_gt_passes": 39,
            "verdict_n_episodes": 300,
            "false_pass_rate": 0.054,
            "false_fail_rate": 0.564,
            "n_inversions_core": 1,
        },
        {
            "condition": "action_gain_0p5",
            "model_key": "oracle",
            "spearman_core": 0.929,
            "spearman_all": 0.964,
            "mmrv_core": 0.032,
            "mean_abs_gap_all": 0.018,
            "verdict_kappa": -0.004,
            "verdict_kappa_ci95": [-0.010, 0.0],
            "verdict_gt_passes": 1,
            "verdict_n_episodes": 300,
            "false_pass_rate": 0.007,
            "false_fail_rate": 1.0,
            "n_inversions_core": 2,
        },
    ]
    md = format_markdown_summary(
        rows,
        title="Test Summary",
        track_label="mixed",
        calibration_info=None,
        conditions=("nominal", "action_gain_0p5"),
        platform_label="test-platform",
    )
    assert "**Platform:** `test-platform`" in md
    assert "0.419 [0.283, 0.577]" in md
    assert "n/a (1/300 pass) | — | —" in md
    assert "-0.004" not in md


def test_action_swap_calibration_validation_and_context_metadata(tmp_path, monkeypatch):
    """Review #4: action-swap refuses missing/stale calibration (no silent fallback) and records exact contexts."""
    from benchmarks import phase1_action_swap as pas

    # 1. Missing calibrated_params.json must raise FileNotFoundError (no silent fallback to DEFAULT_CALIBRATED_PARAMS_PATH).
    empty_dir = tmp_path / "empty_out"
    with pytest.raises(FileNotFoundError, match="Refusing to fall back silently"):
        pas.run_action_swap_suite(
            out_dir=empty_dir,
            conditions=("nominal",),
            models=("exec_nominal",),
            policy_names=("random", "hold"),
            seeds=1,
            horizon=5,
        )

    # 2. Stale calibration fingerprint must raise ValueError.
    stale_dir = tmp_path / "stale_out"
    stale_dir.mkdir()
    (stale_dir / "calibrated_params.json").write_text(
        dumps_strict_json(
            {
                "calibration_fingerprint": "deadbeef" * 8,
                "conditions": {"nominal": {"params": PhysicsParams().to_dict()}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Stale or mismatched calibration artifact"):
        pas.run_action_swap_suite(
            out_dir=stale_dir,
            conditions=("nominal",),
            models=("exec_nominal",),
            policy_names=("random", "hold"),
            seeds=1,
            horizon=5,
        )

    # 3. shared_context and per_model_context accurately track heterogeneous model contexts (e.g. k=2 vs k=4).
    class _DummyK4WorldModel:
        name = "dummy_k4"
        context = 4
        privileged = False
        batched = False

        def reset(self, frames, actions, states=None):
            assert frames.shape[0] == 4 and actions.shape[0] == 3
            return np.tile(np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32), (4, 1))

        def step(self, action):
            return np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)

    orig_loader = pas._load_model_for_condition

    def _patched_loader(model_key, condition, env_id, kit_dir, params_path):
        if model_key == "dummy_k4":
            return _DummyK4WorldModel()
        return orig_loader(model_key, condition, env_id, kit_dir, params_path)

    monkeypatch.setattr(pas, "_load_model_for_condition", _patched_loader)
    out_ctx = tmp_path / "ctx_out"
    res = pas.run_action_swap_suite(
        out_dir=out_ctx,
        conditions=("nominal",),
        models=("oracle", "dummy_k4"),
        policy_names=("random", "hold"),
        seeds=1,
        horizon=10,
    )
    assert res["shared_context"] == 4
    assert res["per_model_context"] == {"oracle": 2, "dummy_k4": 4}
    assert res["conditions"]["nominal"]["shared_context"] == 4
    assert res["conditions"]["nominal"]["per_model_context"] == {"oracle": 2, "dummy_k4": 4}


def test_heldout_calibration_validation_within_calibration_seeds():
    """Review #5: 2-fold disjoint-seed validation strictly within calibration-only custom seeds."""
    trajs = collect_calibration_trajectories(
        env_id="ModoPushT-v0",
        seeds=(100_000, 100_001, 100_002, 100_003),
        policy_specs=(("chase", 0.0),),
        horizon=40,
        use_rgb_readout=False,
        workers=1,
    )
    hv = evaluate_heldout_calibration_validation(trajs)
    assert hv["fold_a_seeds"] == [100_000, 100_001]
    assert hv["fold_b_seeds"] == [100_002, 100_003]
    assert hv["summary"]["mean_heldout_12step_block_xy_rmse_cm"] is not None
    assert "action_gain" in hv["parameter_stability"]
    assert hv["parameter_stability"]["action_gain"]["relative_diff"] < 0.05



# Copyright 2026 Junhao Chen (@yisuanwang), SIGS, Tsinghua University
# SPDX-License-Identifier: Apache-2.0
"""Phase 1 Controlled Physical-Intervention Policy-Ranking & Verdict Benchmark on ModoPushT-v0.

Evaluates world models on the exact ``--track mixed`` policy pool (10 policies, 8 core) and
30 fixed dev start states (``200000-200029``, horizon 150, Protocol 1.0) across four controlled
physical conditions whose initial overhead frames at rest are visually identical:

1. ``nominal``: default ``ModoPushT-v0`` (physics reference: ``PhysicsOracle``)
2. ``slippery``: ``ModoPushTShiftSlippery-v0`` — combined friction-loss + damping x0.3
   (physics reference: ``PhysicsOracle`` on shifted scene)
3. ``sticky``: ``ModoPushTShiftSticky-v0`` — combined friction-loss + damping x3.0
   (physics reference: ``PhysicsOracle`` on shifted scene)
4. ``action_gain_0p5``: opt-in ``ModoPushTActionGain0p5-v0`` — control-mapping action-gain x0.5
   (physics reference: matched ``ActionGainPhysicsOracle``)

Primary evaluation uses image-context ``--track mixed`` (``privileged = False``, ``read_pose`` on
rendered 128x128 RGB context frames). An optional ``--include-state-ablation`` runs the separate
``--track mixed-state`` readout ablation for the executable baselines and stores it in a distinct
artifact/table (never pooled with ``--track mixed``).

Calibration uses strictly disjoint calibration-only custom seeds ``100000-100009`` (20 episodes =
3,000 transitions per condition). Trajectory collection executes state-informed scripted policies
(``chase_eps0``, ``chase_eps0.3``) using ``obs["state"]``, while the parameter fitter receives ONLY
RGB-derived poses (``read_pose(obs["rgb"])``) and converted delta actions (``privileged = False``).
The locked test split (``900000-999999``) is never accessed.

Usage:
    python benchmarks/phase1_intervention_ranking.py --out-dir research/results/phase1_intervention
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Iterator, Sequence

import mujoco
import numpy as np
import scipy
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import modo_sim  # noqa: E402
from modo_sim.bench.constants import BENCHMARK_MUJOCO  # noqa: E402
from modo_sim.bench.fidelity import run_benchmark  # noqa: E402
from modo_sim.bench.metrics import NEAR_TIE, TRIVIAL_POLICIES  # noqa: E402
from modo_sim.bench.splits import DEV_FIRST_SEED, check_seed_range  # noqa: E402
from modo_sim.bench.verify import verify as verify_fidelity_result  # noqa: E402
from modo_sim.cli import TRACKS, download_kit  # noqa: E402

from benchmarks.phase1_action_gain import (  # noqa: E402
    CONDITION_SPECS,
    PHASE1_CONDITIONS,
    assert_gt_cache_condition_isolated,
    dumps_strict_json,
    register_condition_env,
)
from benchmarks.phase1_exec_world_model import (  # noqa: E402
    CALIBRATION_CUSTOM_SEEDS,
    CALIBRATION_EPISODES_PER_CONDITION,
    CALIBRATION_HORIZON,
    CALIBRATION_POLICY_SPECS,
    CALIBRATION_TRANSITIONS_PER_CONDITION,
    SYSID_SPEC_BY_CONDITION,
    SYSID_STATE_SPEC_BY_CONDITION,
    assert_calibration_seeds_disjoint,
    collect_calibration_trajectories,
    compute_calibration_fingerprint,
    evaluate_heldout_calibration_validation,
    fit_physics_params,
    validate_calibration_artifact,
)

DEFAULT_MODELS: tuple[str, ...] = ("oracle", "kit", "exec_nominal", "exec_sysid", "frozen")
STATE_ABLATION_MODELS: tuple[str, ...] = ("exec_nominal", "exec_sysid")

EVALUATED_SOURCE_FILES: tuple[str, ...] = (
    "benchmarks/phase1_action_gain.py",
    "benchmarks/phase1_exec_world_model.py",
    "benchmarks/phase1_intervention_ranking.py",
    "benchmarks/phase1_action_swap.py",
)

DATA_COLLECTION_DISCLOSURE: dict[str, str] = {
    "trajectory_collection_policy": (
        "State-informed scripted geometric exploration policies (chase_eps0, chase_eps0.3) read "
        "obs['state'] during MuJoCo rollouts solely to generate contact-rich calibration trajectories."
    ),
    "parameter_fitter_inputs": (
        "Non-privileged (privileged=False): fit_physics_params() receives ONLY 6-D poses extracted "
        "from 128x128 RGB frames via modo_sim.bench.pose_reader.read_pose(obs['rgb']) and nominal "
        "converted delta actions (ACTION_SCALE=0.02). Zero MuJoCo state, XML, or condition-flag access."
    ),
    "ground_truth_state_scope": (
        "Ground-truth MuJoCo state is used solely for simulator execution, exploration policy "
        "rollout collection, and benchmark coverage/verdict evaluation."
    ),
}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_snapshot(root: Path = ROOT) -> tuple[dict[str, str], str]:
    """Return ``(per_file_sha256, aggregate_source_snapshot_sha256)`` over evaluated Phase 1 files."""
    source_hashes = {rel: _sha256_file(root / rel) for rel in EVALUATED_SOURCE_FILES if (root / rel).exists()}
    canonical = json.dumps(source_hashes, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return source_hashes, hashlib.sha256(canonical).hexdigest()


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


@contextmanager
def _scoped_env(updates: dict[str, str | None]) -> Iterator[None]:
    prev = {k: os.environ.get(k) for k in updates}
    try:
        for k, v in updates.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, old in prev.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old


def _rank_inversion_pairs(rows: list[dict[str, Any]], tol: float = NEAR_TIE) -> list[dict[str, Any]]:
    """All policy pairs separated by > ``tol`` in true coverage whose predicted order flips."""
    inversions: list[dict[str, Any]] = []
    for i, a in enumerate(rows):
        for b in rows[i + 1 :]:
            ga, gb = float(a["gt_final_coverage"]), float(b["gt_final_coverage"])
            wa, wb = float(a["wm_final_coverage"]), float(b["wm_final_coverage"])
            if abs(ga - gb) <= tol:
                continue
            if (ga > gb and wa <= wb) or (gb > ga and wb <= wa):
                better, worse = (a, b) if ga > gb else (b, a)
                inversions.append(
                    {
                        "better_in_physics": better["policy"],
                        "worse_in_physics": worse["policy"],
                        "gt_gap": round(float(better["gt_final_coverage"]) - float(worse["gt_final_coverage"]), 4),
                        "wm_gap": round(float(better["wm_final_coverage"]) - float(worse["wm_final_coverage"]), 4),
                    }
                )
    inversions.sort(key=lambda x: x["gt_gap"], reverse=True)
    return inversions


def _compact_metrics(result: dict[str, Any], condition: str, model_key: str) -> dict[str, Any]:
    s = result["summary"]
    core = s.get("core") or {}
    v = s.get("verdicts") or {}
    rows = result["policies"]
    core_rows = [r for r in rows if r["policy"] not in set(TRIVIAL_POLICIES)]
    inversions_all = _rank_inversion_pairs(rows)
    inversions_core = _rank_inversion_pairs(core_rows)
    both_pass = v.get("both_pass")
    false_fail = v.get("false_fail")
    gt_passes = (
        int(both_pass) + int(false_fail)
        if isinstance(both_pass, int) and isinstance(false_fail, int)
        else None
    )
    return {
        "condition": condition,
        "env_id": CONDITION_SPECS[condition]["env_id"],
        "physics_reference": CONDITION_SPECS[condition]["physics_reference_description"],
        "model_key": model_key,
        "world_model_name": s["world_model"],
        "spearman_all": s.get("spearman"),
        "spearman_all_ci95": (s.get("ci95") or {}).get("spearman"),
        "mmrv_all": s.get("mmrv"),
        "mean_abs_gap_all": s.get("mean_abs_gap"),
        "spearman_core": core.get("spearman"),
        "spearman_core_ci95": (core.get("ci95") or {}).get("spearman"),
        "kendall_core": core.get("kendall_tau_b"),
        "mmrv_core": core.get("mmrv"),
        "pairwise_agreement_tol0p02": s.get("pairwise_agreement_tol0.02"),
        "verdict_kappa": v.get("kappa"),
        "verdict_kappa_ci95": (v.get("ci95") or {}).get("kappa"),
        "verdict_gt_passes": gt_passes,
        "verdict_n_episodes": v.get("n_episodes"),
        "verdict_gt_pass_rate": v.get("gt_pass_rate"),
        "verdict_agreement": v.get("agreement"),
        "false_pass_rate": v.get("false_pass_rate"),
        "false_fail_rate": v.get("false_fail_rate"),
        "pass_rate_bias": v.get("pass_rate_bias"),
        "verdict_mcc": v.get("mcc"),
        "deployment_regret": v.get("deployment_regret"),
        "n_inversions_all": len(inversions_all),
        "n_inversions_core": len(inversions_core),
        "top_core_inversions": inversions_core[:5],
    }


def _calibration_header(
    expected_fp: str,
    fp_inputs: dict[str, Any],
    overlaps: dict[str, list[tuple[int, int]]],
) -> dict[str, Any]:
    return {
        "description": (
            "Non-privileged pure-NumPy parameter fitting from (read_pose(obs_rgb), converted_delta_action) "
            "on calibration-only custom seeds 100000-100009. Stage 1 fits scalar action_gain with nominal "
            "pusher PD servo prior (pusher_kp=9960, pusher_damping=100) fixed; Stage 2 jointly fits six "
            "effective tabletop/contact model parameters."
        ),
        "calibration_fingerprint": expected_fp,
        "calibration_fingerprint_inputs": fp_inputs,
        "data_collection_disclosure": DATA_COLLECTION_DISCLOSURE,
        "seed_provenance": {
            "label": (
                "calibration-only custom seeds (explicitly distinct from Modo dev 200000-599999 "
                "and locked test 900000-999999)"
            ),
            "seeds": list(CALIBRATION_CUSTOM_SEEDS),
            "seed_overlaps": overlaps,
            "policies": [f"{s[0]}_eps{s[1]:g}" if len(s) == 2 else str(s[0]) for s in CALIBRATION_POLICY_SPECS],
            "horizon": CALIBRATION_HORIZON,
            "episodes_per_condition": CALIBRATION_EPISODES_PER_CONDITION,
            "transitions_per_condition": CALIBRATION_TRANSITIONS_PER_CONDITION,
            "collection_policy_input": "obs['state'] (state-informed scripted exploration policy only)",
            "parameter_fitter_observation_interface": (
                "128x128 RGB frames -> modo_sim.bench.pose_reader.read_pose (zero MuJoCo state/XML access)"
            ),
            "parameter_fitter_action_interface": (
                "converted nominal delta actions via modo_sim.bench.policies.to_delta (ACTION_SCALE=0.02)"
            ),
        },
        "exec_nominal_protocol": (
            "Fitted ONCE on nominal ModoPushT-v0 using the 20 calibration-only custom episodes "
            "(seeds 100000-100009 x {chase_eps0, chase_eps0.3} x 150 steps = 3,000 transitions) "
            "and kept strictly fixed across all four evaluated conditions."
        ),
        "exec_sysid_protocol": (
            "Condition-specific known-condition adaptation reported separately from exec_nominal; "
            "re-fits only the scalar model parameters per condition using that condition's 20 "
            "calibration-only custom episodes (3,000 transitions) from (read_pose(obs_rgb), converted_delta_action)."
        ),
        "conditions": {},
    }


def run_calibration(
    out_path: Path,
    conditions: Sequence[str] = PHASE1_CONDITIONS,
    force: bool = False,
    include_heldout_validation: bool = True,
) -> dict[str, Any]:
    """Fit non-privileged model parameters per condition on calibration-only custom seeds 100000-100009.

    Validates ``calibration_fingerprint`` before reusing any existing ``calibrated_params.json``;
    stale or mismatched calibration artifacts raise ``ValueError`` rather than being silently reused.
    """
    overlaps = assert_calibration_seeds_disjoint(CALIBRATION_CUSTOM_SEEDS)
    expected_fp, fp_inputs = compute_calibration_fingerprint()

    cal_data: dict[str, Any]
    if out_path.exists() and not force:
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        # Refuse stale or mismatched calibration artifacts loudly instead of silently reusing them.
        validate_calibration_artifact(existing, expected_fp, required_conditions=(), source_label=str(out_path))
        if all(c in existing.get("conditions", {}) for c in conditions):
            return existing
        cal_data = existing
    else:
        cal_data = _calibration_header(expected_fp, fp_inputs, overlaps)

    for cond in conditions:
        if cond in cal_data["conditions"] and not force:
            continue
        t0 = time.perf_counter()
        env_id = register_condition_env(cond)
        print(
            f"[calibrate] condition={cond} env_id={env_id} "
            f"(calibration-only custom seeds {CALIBRATION_CUSTOM_SEEDS[0]}-{CALIBRATION_CUSTOM_SEEDS[-1]}, "
            f"{CALIBRATION_EPISODES_PER_CONDITION} episodes, RGB read_pose -> fitter)...",
            flush=True,
        )
        trajs = collect_calibration_trajectories(
            env_id=env_id,
            seeds=CALIBRATION_CUSTOM_SEEDS,
            policy_specs=CALIBRATION_POLICY_SPECS,
            horizon=CALIBRATION_HORIZON,
            use_rgb_readout=True,
        )
        params, diag = fit_physics_params(trajs)
        entry: dict[str, Any] = {
            "env_id": env_id,
            "physics_reference": CONDITION_SPECS[cond]["physics_reference_description"],
            "params": params.to_dict(),
            "diagnostics": diag,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
        if include_heldout_validation:
            entry["heldout_validation"] = evaluate_heldout_calibration_validation(trajs)
        cal_data["conditions"][cond] = entry
        print(
            f"  fitted action_gain={params.action_gain:.3f} lin_fric={params.block_lin_friction:.2f} "
            f"lin_damp={params.block_lin_damping:.2f} fit_12step_xy_rmse={diag['contact_12step_block_xy_rmse_cm']} cm "
            f"({entry['elapsed_seconds']} s)",
            flush=True,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(dumps_strict_json(cal_data, indent=2), encoding="utf-8")
    return cal_data


def _resolve_model_spec(
    model_key: str,
    condition: str,
    kit_dir: Path | None,
    state_track: bool = False,
) -> tuple[str, dict[str, str | None], str]:
    """Return ``(world_model_spec, scoped_env_vars, model_role)``."""
    if model_key == "oracle":
        spec = str(CONDITION_SPECS[condition]["physics_reference_spec"])
        env_vars: dict[str, str | None] = {"MODO_ALLOW_PRIVILEGED": "1"} if ":" in spec else {}
        return spec, env_vars, "physics_reference"
    if model_key == "frozen":
        return "frozen", {}, "lower_bound_frozen"
    if model_key == "kit":
        if state_track:
            raise ValueError("kit reads RGB frames and does not run on --track mixed-state")
        assert kit_dir is not None
        return str(kit_dir / "world_model" / "wm.pt"), {}, "neural_wm_fixed"
    if model_key == "exec_nominal":
        spec = (
            "state:benchmarks.phase1_exec_world_model:ExecNominalStateWorldModel"
            if state_track
            else "benchmarks.phase1_exec_world_model:ExecNominalWorldModel"
        )
        return spec, {}, "exec_nominal_fixed"
    if model_key == "exec_sysid":
        spec = SYSID_STATE_SPEC_BY_CONDITION[condition] if state_track else SYSID_SPEC_BY_CONDITION[condition]
        return spec, {}, "exec_sysid_adapted"
    raise ValueError(f"Unknown model key {model_key!r}")


def _fmt(val: float | None, digits: int = 3) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "n/a"
    v = 0.0 if abs(float(val)) < 0.5 * (10.0 ** (-digits)) else float(val)
    return f"{v:.{digits}f}"


def _fmt_kappa_with_ci(row: dict[str, Any]) -> tuple[str, str, str]:
    """Format ``(verdict_kappa_ci, false_pass, false_fail)``, suppressing uninformative kappa."""
    gt_passes = row.get("verdict_gt_passes")
    n_ep = row.get("verdict_n_episodes")
    if (isinstance(gt_passes, int) and gt_passes <= 1) or (
        gt_passes is None and row.get("condition") == "action_gain_0p5"
    ):
        if isinstance(gt_passes, int) and isinstance(n_ep, int):
            return f"n/a ({gt_passes}/{n_ep} pass)", "—", "—"
        return "n/a (ranking only)", "—", "—"
    kappa_str = _fmt(row.get("verdict_kappa"))
    ci = row.get("verdict_kappa_ci95")
    if isinstance(ci, (list, tuple)) and len(ci) == 2 and ci[0] is not None and ci[1] is not None:
        kappa_str = f"{kappa_str} [{_fmt(ci[0])}, {_fmt(ci[1])}]"
    return kappa_str, _fmt(row.get("false_pass_rate")), _fmt(row.get("false_fail_rate"))


def format_markdown_summary(
    summary_rows: list[dict[str, Any]],
    title: str,
    track_label: str,
    calibration_info: dict[str, Any] | None,
    conditions: Sequence[str] = PHASE1_CONDITIONS,
    platform_label: str | None = None,
) -> str:
    plat = platform_label or f"{platform.platform()} (MuJoCo {mujoco.__version__})"
    lines = [
        f"# {title}",
        "",
        f"- **Platform:** `{plat}`",
        f"- **Track:** `{track_label}` (10 policies, 8 core; 30 dev start states `200000-200029`, horizon `150`, Protocol `1.0`)",
        "- **Locked test split (`900000-999999`):** Completely untouched.",
        "- **Undefined JSON metrics (`null` / `n/a`):** Rank/linear correlations are serialized as strict JSON `null` (`allow_nan=False`) whenever predicted or true scores have zero variance (e.g., `FrozenWorld`).",
    ]
    if calibration_info is not None:
        lines += [
            "- **Calibration-only custom seeds (`100000-100009`):** Verified disjoint from dev and locked test via `seed_overlaps()`.",
            f"- **`exec_nominal` budget:** {calibration_info['exec_nominal_protocol']}",
            f"- **`exec_sysid` budget (reported separately):** {calibration_info['exec_sysid_protocol']}",
        ]
    lines += [
        "",
        "## Matched Physics References per Condition",
        "",
        "| Condition | Env ID | Intervention Type | Matched MuJoCo Physics Reference |",
        "|---|---|---|---|",
    ]
    for cond in conditions:
        spec = CONDITION_SPECS[cond]
        lines.append(
            f"| `{cond}` | `{spec['env_id']}` | `{spec['intervention_type']}` | {spec['physics_reference_description']} |"
        )
    lines += [
        "",
        f"## Ranking & Verdict Summary (`{track_label}`)",
        "",
        "> **Verdict reporting note:** When physics passes at most 1 of 300 episodes (e.g., `action_gain_0p5`), "
        "Cohen's kappa carries no information; ranking fidelity only is reported for that condition (`n/a` in verdict columns). "
        "For all other conditions, 95% start-state cluster bootstrap confidence intervals are shown next to kappa.",
        "",
        "| Condition | Model | Physics Ref | Core Spearman | All Spearman | Core MMRV | Mean \\|Gap\\| | Verdict Kappa (95% CI) | False Pass | False Fail | Core Inversions |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        ref_short = CONDITION_SPECS[r["condition"]]["physics_reference_name"]
        kappa_col, fp_col, ff_col = _fmt_kappa_with_ci(r)
        lines.append(
            f"| `{r['condition']}` | `{r['model_key']}` | `{ref_short}` "
            f"| {_fmt(r['spearman_core'])} | {_fmt(r['spearman_all'])} "
            f"| {_fmt(r['mmrv_core'])} | {_fmt(r['mean_abs_gap_all'])} "
            f"| {kappa_col} | {fp_col} | {ff_col} "
            f"| {r['n_inversions_core']} |"
        )
    lines.append("")
    return "\n".join(lines)


def build_provenance_manifest(
    out_dir: Path,
    calibration_data: dict[str, Any] | None,
    kit_dir: Path | None,
    cli_args: dict[str, Any],
) -> dict[str, Any]:
    """Write complete cryptographic provenance linking code snapshot, calibration, Kit assets, and results."""
    source_hashes, source_snapshot_sha256 = _source_snapshot(ROOT)
    wm_pt = (kit_dir / "world_model" / "wm.pt") if kit_dir is not None else None
    kit_cfg = (kit_dir / "config.json") if kit_dir is not None else None

    dp_hashes: dict[str, str] = {}
    if kit_dir is not None:
        for step in TRACKS["mixed"]["steps"]:
            rel = f"policies/dp_pusht_state_step{step}.pt"
            p = kit_dir / rel
            if p.exists():
                dp_hashes[rel] = _sha256_file(p)

    # Link all generated JSON result artifacts in out_dir (excluding provenance_manifest.json itself).
    result_hashes: dict[str, str] = {}
    for p in sorted(out_dir.rglob("*.json")):
        rel = p.relative_to(out_dir).as_posix()
        if rel == "provenance_manifest.json":
            continue
        result_hashes[rel] = _sha256_file(p)

    cond_map = (calibration_data or {}).get("conditions", {})
    base_commit = _git_commit()
    manifest: dict[str, Any] = {
        "schema": "phase1_provenance_v2",
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "author": "Junhao Chen (@yisuanwang), SIGS, Tsinghua University, junhao-c24@mails.tsinghua.edu.cn",
        "discussion_ref": "https://github.com/CLICKPCLICK/modo-sim/discussions/564",
        "git_commit": base_commit,
        "base_git_commit": base_commit,
        "git_commit_note": (
            "base_git_commit records the repository HEAD at result-generation time (upstream base before "
            "the PR commit itself, since a committed manifest cannot contain its own commit SHA). "
            "source_snapshot_sha256 and source_file_sha256 unambiguously identify the exact Phase 1 code."
        ),
        "source_snapshot_sha256": source_snapshot_sha256,
        "source_file_sha256": source_hashes,
        "calibration_fingerprint": (calibration_data or {}).get("calibration_fingerprint"),
        "executable_model_provenance": {
            "synthesis_method": (
                "hand-engineered pure-NumPy 2-D rigid-body/contact physics + two-stage SciPy parameter "
                "fitting (Stage 1: 1-D bounded action_gain with fixed nominal servo prior; Stage 2: "
                "multi-start Nelder-Mead over six effective tabletop/contact parameters; no LLM-generated runtime code)"
            ),
            "privileged": False,
            "data_collection_disclosure": DATA_COLLECTION_DISCLOSURE,
            "observation_interface_primary": "128x128 RGB frames -> modo_sim.bench.pose_reader.read_pose",
            "observation_interface_ablation": "StateContext (mixed-state ablation only, reported separately)",
            "action_interface": "nominal converted delta actions via modo_sim.bench.policies.to_delta (ACTION_SCALE=0.02)",
            "no_hidden_intervention_flags": True,
            "no_mujoco_xml_access": True,
        },
        "calibration_provenance": (calibration_data or {}).get("seed_provenance"),
        "exec_nominal_params_sha256": (
            cond_map["nominal"]["diagnostics"]["params_sha256"] if "nominal" in cond_map else None
        ),
        "exec_sysid_params_sha256": {
            cond: info["diagnostics"]["params_sha256"] for cond, info in cond_map.items()
        },
        "kit_snapshot_revision": kit_dir.name if kit_dir is not None else None,
        "kit_config_sha256": _sha256_file(kit_cfg) if (kit_cfg is not None and kit_cfg.exists()) else None,
        "kit_world_model_sha256": _sha256_file(wm_pt) if (wm_pt is not None and wm_pt.exists()) else None,
        "dp_policy_checkpoints_sha256": dp_hashes,
        "result_artifacts_sha256": result_hashes,
        "locked_test_split_untouched": True,
        "versions": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "modo_sim": modo_sim.__version__,
            "mujoco": mujoco.__version__,
            "mujoco_matches_benchmark": mujoco.__version__ == BENCHMARK_MUJOCO,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "torch": torch.__version__,
        },
        "cli_config": cli_args,
    }
    (out_dir / "provenance_manifest.json").write_text(dumps_strict_json(manifest, indent=2), encoding="utf-8")
    return manifest


def resolve_calibration_conditions(conditions: Sequence[str], models: Sequence[str]) -> list[str]:
    """Determine which conditions must be calibrated for ``(conditions, models)``.

    Explicitly includes ``"nominal"`` whenever ``"exec_nominal"`` is evaluated (even if the user
    selected a subset excluding ``"nominal"``, e.g., ``--conditions slippery``).
    """
    needed: list[str] = []
    if "exec_nominal" in models:
        needed.append("nominal")
    if "exec_sysid" in models:
        for cond in conditions:
            if cond not in needed:
                needed.append(cond)
    return needed


def run_suite(
    out_dir: Path,
    conditions: Sequence[str] = PHASE1_CONDITIONS,
    models: Sequence[str] = DEFAULT_MODELS,
    seeds: int = 30,
    first_seed: int = DEV_FIRST_SEED,
    horizon: int = 150,
    gt_cache_root: Path | None = None,
    kit_dir: Path | None = None,
    include_state_ablation: bool = True,
    force_calibration: bool = False,
    bootstrap: int = 1000,
) -> dict[str, Any]:
    """Run the full Phase 1 intervention ranking suite and write verified strict-JSON/Markdown artifacts."""
    # Enforce split discipline: dev seeds only, locked test range strictly untouched.
    split_label = check_seed_range(first_seed, seeds, split=None)
    if split_label in ("test", "unlocked-test"):
        raise ValueError("Phase 1 development runs must NOT touch the locked test split (900000-999999).")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mixed_dir = out_dir / "mixed"
    mixed_dir.mkdir(parents=True, exist_ok=True)
    gt_root = Path(gt_cache_root) if gt_cache_root is not None else (out_dir / ".gt_cache")

    need_kit_wm = "kit" in models
    resolved_kit_dir = download_kit("mixed", need_kit_wm, kit_dir)
    track = TRACKS["mixed"]
    dp_policies = [resolved_kit_dir / "policies" / f"dp_pusht_state_step{s}.pt" for s in track["steps"]]

    # Step 1: Calibrate all required conditions (explicitly ensuring "nominal" whenever exec_nominal is run).
    cal_path = out_dir / "calibrated_params.json"
    cal_conditions = resolve_calibration_conditions(conditions, models)
    cal_data: dict[str, Any] | None = None
    if cal_conditions:
        cal_data = run_calibration(cal_path, conditions=cal_conditions, force=force_calibration)
    cal_fp = cal_data["calibration_fingerprint"] if cal_data is not None else None
    nominal_params_sha = (
        cal_data["conditions"]["nominal"]["diagnostics"]["params_sha256"]
        if (cal_data is not None and "nominal" in cal_data.get("conditions", {}))
        else None
    )

    # Step 2: Primary --track mixed evaluation across all requested conditions and models.
    mixed_rows: list[dict[str, Any]] = []
    physics_gt_by_condition: dict[str, dict[str, float]] = {}

    for cond in conditions:
        env_id = register_condition_env(cond)
        spec = CONDITION_SPECS[cond]
        cond_gt_cache = assert_gt_cache_condition_isolated(
            gt_root / cond,
            condition=cond,
            env_id=env_id,
            action_gain=spec["action_gain"],
        )
        for model_key in models:
            wm_spec, extra_env, role = _resolve_model_spec(model_key, cond, resolved_kit_dir, state_track=False)
            t0 = time.perf_counter()
            print(
                f"\n[mixed] condition={cond} ({env_id})  model={model_key}  "
                f"physics_ref={spec['physics_reference_name']}",
                flush=True,
            )
            scoped = {**extra_env, "MODO_PHASE1_PARAMS_PATH": str(cal_path)}
            with _scoped_env(scoped):
                res = run_benchmark(
                    wm_spec,
                    policies=dp_policies,
                    expert_eps=track["expert_eps"],
                    references=True,
                    seeds=seeds,
                    first_seed=first_seed,
                    horizon=horizon,
                    protocol="1.0",
                    workers=1,
                    bootstrap=bootstrap,
                    batch=True,
                    velocity="diff",
                    gt_cache=cond_gt_cache,
                    env_id=env_id,
                    verbose=True,
                )
            cal_meta: dict[str, Any] | None = None
            if model_key == "exec_nominal":
                cal_meta = {
                    "type": "fixed_nominal_fit",
                    "calibration_condition": "nominal",
                    "calibration_fingerprint": cal_fp,
                    "calibration_seeds_label": "calibration-only custom seeds",
                    "calibration_seeds": list(CALIBRATION_CUSTOM_SEEDS),
                    "episodes": CALIBRATION_EPISODES_PER_CONDITION,
                    "transitions": CALIBRATION_TRANSITIONS_PER_CONDITION,
                    "params_sha256": nominal_params_sha,
                    "parameters_fixed_across_conditions": True,
                }
            elif model_key == "exec_sysid":
                assert cal_data is not None
                cal_meta = {
                    "type": "condition_specific_known_condition_adaptation",
                    "calibration_condition": cond,
                    "calibration_fingerprint": cal_fp,
                    "calibration_seeds_label": "calibration-only custom seeds",
                    "calibration_seeds": list(CALIBRATION_CUSTOM_SEEDS),
                    "episodes": CALIBRATION_EPISODES_PER_CONDITION,
                    "transitions": CALIBRATION_TRANSITIONS_PER_CONDITION,
                    "params_sha256": cal_data["conditions"][cond]["diagnostics"]["params_sha256"],
                    "privileged": False,
                }
            res["summary"]["track"] = "mixed"
            res["summary"]["phase1"] = {
                "condition": cond,
                "env_id": env_id,
                "intervention_type": spec["intervention_type"],
                "condition_description": spec["description"],
                "physics_reference": {
                    "name": spec["physics_reference_name"],
                    "description": spec["physics_reference_description"],
                },
                "model_key": model_key,
                "model_role": role,
                "calibration": cal_meta,
                "elapsed_seconds": round(time.perf_counter() - t0, 2),
            }
            strict_text = dumps_strict_json(res, indent=1)
            parsed_strict = json.loads(strict_text)
            errors = verify_fidelity_result(parsed_strict)
            if errors:
                raise RuntimeError(f"modo-eval verify failed for ({cond}, {model_key}): {errors}")

            out_file = mixed_dir / f"{cond}__{model_key}.json"
            out_file.write_text(strict_text, encoding="utf-8")
            compact = _compact_metrics(parsed_strict, cond, model_key)
            mixed_rows.append(compact)
            if cond not in physics_gt_by_condition:
                physics_gt_by_condition[cond] = {
                    r["policy"]: round(float(r["gt_final_coverage"]), 4) for r in parsed_strict["policies"]
                }

    # Cross-condition physics rank movements relative to nominal (when nominal is present).
    physics_shift_summary: dict[str, Any] = {}
    nom_scores = physics_gt_by_condition.get("nominal")
    for cond, scores in physics_gt_by_condition.items():
        entry_gt: dict[str, Any] = {
            "env_id": CONDITION_SPECS[cond]["env_id"],
            "physics_reference": CONDITION_SPECS[cond]["physics_reference_description"],
            "policy_gt_final_coverage": scores,
        }
        if nom_scores is not None:
            entry_gt["mean_coverage_delta_vs_nominal"] = round(
                float(np.mean([scores[p] - nom_scores[p] for p in nom_scores])), 4
            )
        physics_shift_summary[cond] = entry_gt

    _, source_snapshot_sha256 = _source_snapshot(ROOT)
    mixed_summary = {
        "track": "mixed",
        "split": split_label,
        "first_seed": first_seed,
        "seeds": seeds,
        "horizon": horizon,
        "protocol": "1.0",
        "source_snapshot_sha256": source_snapshot_sha256,
        "calibration_fingerprint": cal_fp,
        "locked_test_split_untouched": True,
        "non_finite_serialization": "Strict JSON (allow_nan=False); undefined correlations serialized as null.",
        "conditions": {c: CONDITION_SPECS[c] for c in conditions},
        "physics_ground_truth_by_condition": physics_shift_summary,
        "results": mixed_rows,
    }
    (out_dir / "mixed_summary.json").write_text(dumps_strict_json(mixed_summary, indent=2), encoding="utf-8")
    (out_dir / "mixed_summary.md").write_text(
        format_markdown_summary(
            mixed_rows,
            "Phase 1 Physical-Intervention Ranking (Primary: --track mixed)",
            "mixed",
            cal_data,
            conditions=conditions,
        ),
        encoding="utf-8",
    )

    # Step 3: Separate --track mixed-state ablation (never pooled with --track mixed).
    ablation_rows: list[dict[str, Any]] = []
    if include_state_ablation and any(m in models for m in STATE_ABLATION_MODELS):
        ablation_dir = out_dir / "mixed_state_ablation"
        ablation_dir.mkdir(parents=True, exist_ok=True)
        for cond in conditions:
            env_id = register_condition_env(cond)
            spec = CONDITION_SPECS[cond]
            cond_gt_cache = assert_gt_cache_condition_isolated(
                gt_root / cond,
                condition=cond,
                env_id=env_id,
                action_gain=spec["action_gain"],
            )
            for model_key in STATE_ABLATION_MODELS:
                if model_key not in models:
                    continue
                wm_spec, extra_env, role = _resolve_model_spec(model_key, cond, resolved_kit_dir, state_track=True)
                t0 = time.perf_counter()
                print(
                    f"\n[mixed-state ablation] condition={cond} ({env_id})  model={model_key}+state_context",
                    flush=True,
                )
                scoped = {**extra_env, "MODO_PHASE1_PARAMS_PATH": str(cal_path)}
                with _scoped_env(scoped):
                    res = run_benchmark(
                        wm_spec,
                        policies=dp_policies,
                        expert_eps=track["expert_eps"],
                        references=True,
                        seeds=seeds,
                        first_seed=first_seed,
                        horizon=horizon,
                        protocol="1.0",
                        workers=1,
                        bootstrap=bootstrap,
                        batch=True,
                        velocity="diff",
                        gt_cache=cond_gt_cache,
                        env_id=env_id,
                        verbose=True,
                    )
                res["summary"]["track"] = "mixed-state"
                res["summary"]["phase1"] = {
                    "condition": cond,
                    "env_id": env_id,
                    "intervention_type": spec["intervention_type"],
                    "physics_reference": {
                        "name": spec["physics_reference_name"],
                        "description": spec["physics_reference_description"],
                    },
                    "model_key": f"{model_key}+state_context",
                    "model_role": f"{role}_state_ablation",
                    "calibration_fingerprint": cal_fp,
                    "ablation_note": (
                        "Separate --track mixed-state readout ablation; NOT comparable to or pooled with --track mixed."
                    ),
                    "elapsed_seconds": round(time.perf_counter() - t0, 2),
                }
                strict_text = dumps_strict_json(res, indent=1)
                parsed_strict = json.loads(strict_text)
                errors = verify_fidelity_result(parsed_strict)
                if errors:
                    raise RuntimeError(f"modo-eval verify failed for mixed-state ({cond}, {model_key}): {errors}")
                out_file = ablation_dir / f"{cond}__{model_key}_state.json"
                out_file.write_text(strict_text, encoding="utf-8")
                ablation_rows.append(_compact_metrics(parsed_strict, cond, f"{model_key}+state_context"))

        ablation_summary = {
            "track": "mixed-state",
            "ablation_note": (
                "Separate readout-free dynamics ablation via StateContext; "
                "results are kept strictly distinct from primary --track mixed image-context results."
            ),
            "split": split_label,
            "first_seed": first_seed,
            "seeds": seeds,
            "horizon": horizon,
            "protocol": "1.0",
            "source_snapshot_sha256": source_snapshot_sha256,
            "calibration_fingerprint": cal_fp,
            "results": ablation_rows,
        }
        (out_dir / "mixed_state_ablation_summary.json").write_text(
            dumps_strict_json(ablation_summary, indent=2), encoding="utf-8"
        )
        (out_dir / "mixed_state_ablation_summary.md").write_text(
            format_markdown_summary(
                ablation_rows,
                "Phase 1 Separate Readout Ablation (--track mixed-state, NOT pooled with --track mixed)",
                "mixed-state",
                cal_data,
                conditions=conditions,
            ),
            encoding="utf-8",
        )

    build_provenance_manifest(
        out_dir=out_dir,
        calibration_data=cal_data,
        kit_dir=resolved_kit_dir,
        cli_args={
            "conditions": list(conditions),
            "models": list(models),
            "seeds": seeds,
            "first_seed": first_seed,
            "horizon": horizon,
            "include_state_ablation": include_state_ablation,
            "bootstrap": bootstrap,
        },
    )
    return {"mixed": mixed_summary, "ablation_count": len(ablation_rows)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=Path("research/results/phase1_intervention"))
    ap.add_argument("--conditions", nargs="+", choices=list(PHASE1_CONDITIONS), default=list(PHASE1_CONDITIONS))
    ap.add_argument("--models", nargs="+", choices=list(DEFAULT_MODELS), default=list(DEFAULT_MODELS))
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--first-seed", type=int, default=DEV_FIRST_SEED)
    ap.add_argument("--horizon", type=int, default=150)
    ap.add_argument("--gt-cache", type=Path, default=None, help="Root directory for per-condition isolated GT caches.")
    ap.add_argument("--kit-dir", type=Path, default=None)
    ap.add_argument("--skip-state-ablation", action="store_true", help="Skip separate --track mixed-state ablation.")
    ap.add_argument("--force-calibration", action="store_true", help="Re-run calibration even if cached.")
    ap.add_argument("--bootstrap", type=int, default=1000)
    args = ap.parse_args(argv)
    run_suite(
        out_dir=args.out_dir,
        conditions=args.conditions,
        models=args.models,
        seeds=args.seeds,
        first_seed=args.first_seed,
        horizon=args.horizon,
        gt_cache_root=args.gt_cache,
        kit_dir=args.kit_dir,
        include_state_ablation=not args.skip_state_ablation,
        force_calibration=args.force_calibration,
        bootstrap=args.bootstrap,
    )
    print(f"\nPhase 1 intervention ranking complete -> {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

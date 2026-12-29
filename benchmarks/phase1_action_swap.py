# Copyright 2026 Junhao Chen (@yisuanwang), SIGS, Tsinghua University
# SPDX-License-Identifier: Apache-2.0
"""Phase 1 Cross-Policy Action-Swap Counterfactual Evaluation on ModoPushT-v0.

Uses ONLY the 30 standard dev starting states (``200000-200029``, horizon 150, Protocol 1.0
``K = 2`` context; mid-episode contact hand-over is deferred to a follow-up extension).
For each physical condition (``nominal``, ``slippery``, ``sticky``, ``action_gain_0p5``) and
each start state:

1. Records the executed converted delta-action sequences (via nominal ``to_delta``) from six
   contrasting policy families in the ``--track mixed`` pool:
   ``dp_pusht_state_step90000``, ``dp_pusht_state_step10000``, ``expert_eps0``, ``expert_eps0.5``,
   ``random``, and ``hold``.
2. Replays those exact six recorded action sequences open-loop from the IDENTICAL start state and
   Protocol 1.0 context in both the condition's MuJoCo environment and every evaluated world model
   (``oracle`` / matched ``ActionGainPhysicsOracle``, ``kit``, ``exec_nominal``, ``exec_sysid``,
   ``frozen``).
3. Reports counterfactual pose divergence (cm + yaw), counterfactual sensitivity ratio
   (``mean(delta_pose_wm) / mean(delta_pose_gt)``), counterfactual coverage-delta MAE, pairwise
   branch-ordering agreement (for pairs with ``|delta_cov_gt| > 0.02``), per-start-state Spearman
   over swapped branches, top-1 hit rate, and counterfactual regret.

Usage:
    python benchmarks/phase1_action_swap.py --out-dir results/phase1_intervention
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Iterator, Sequence

import gymnasium as gym
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import modo_sim  # noqa: E402,F401
from modo_sim.bench.metrics import NEAR_TIE, spearman  # noqa: E402
from modo_sim.bench.policies import make_policy, to_delta  # noqa: E402
from modo_sim.bench.protocol import coverage_of, run_ground_truth  # noqa: E402
from modo_sim.bench.splits import DEV_FIRST_SEED, check_seed_range  # noqa: E402
from modo_sim.bench.world_model_api import load_world_model  # noqa: E402
from modo_sim.cli import download_kit  # noqa: E402
from modo_sim.env import scene_path  # noqa: E402
from modo_sim.physics.mujoco_backend import MujocoBackend  # noqa: E402

from benchmarks.phase1_action_gain import (  # noqa: E402
    CONDITION_SPECS,
    PHASE1_CONDITIONS,
    register_condition_env,
)
from benchmarks.phase1_exec_world_model import (  # noqa: E402
    DEFAULT_CALIBRATED_PARAMS_PATH,
    SYSID_SPEC_BY_CONDITION,
)

ACTION_SWAP_POLICIES: tuple[str, ...] = (
    "dp_pusht_state_step90000",
    "dp_pusht_state_step10000",
    "expert_eps0",
    "expert_eps0.5",
    "random",
    "hold",
)
DEFAULT_MODELS: tuple[str, ...] = ("oracle", "kit", "exec_nominal", "exec_sysid", "frozen")
YAW_SCALE_M_PER_RAD: float = 0.05
TOP1_TIE_TOL: float = 0.01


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


def _block_pose_xyyaw(pose6: np.ndarray) -> np.ndarray:
    return np.array([pose6[2], pose6[3], np.arctan2(pose6[5], pose6[4])], dtype=np.float64)


def _pose_distance_m(a: np.ndarray, b: np.ndarray, yaw_scale: float = YAW_SCALE_M_PER_RAD) -> float:
    dyaw = float(np.arctan2(np.sin(a[2] - b[2]), np.cos(a[2] - b[2])))
    return float(np.hypot(a[0] - b[0], a[1] - b[1]) + yaw_scale * abs(dyaw))


def _policy_spec_for_name(name: str, kit_dir: Path) -> tuple[Any, ...]:
    if name.startswith("dp_"):
        return ("dp", str(kit_dir / "policies" / f"{name}.pt"))
    if name.startswith("expert_eps"):
        return ("expert", float(name.split("expert_eps", 1)[1]))
    if name in ("random", "hold"):
        return (name,)
    raise ValueError(f"Unsupported action-swap policy {name!r}")


def _shared_context(seed: int, k: int, env_id: str, nominal_backend: MujocoBackend) -> dict[str, np.ndarray]:
    """Protocol 1.0 start context shared across all swapped branches: K frames + K-1 hold actions."""
    states, frames, _, deltas, _ = run_ground_truth(
        make_policy(("hold",)),
        seed=seed,
        horizon=k - 1,
        context=k,
        matched=True,
        backend=nominal_backend,
        env_id=env_id,
        n_frames=k,
    )
    return {
        "frames": np.asarray(frames[:k], dtype=np.uint8),
        "actions": np.asarray(deltas[: k - 1], dtype=np.float32).reshape(k - 1, 2),
        "states": np.asarray(states[:k], dtype=np.float32),
    }


def _record_policy_delta_sequence(
    policy,
    seed: int,
    ctx: dict[str, np.ndarray],
    horizon: int,
    env_id: str,
    nominal_backend: MujocoBackend,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Record ``horizon`` converted delta actions after the shared context and return ``(deltas, final_block_pose, final_cov)``."""
    env = gym.make(env_id, obs_mode="state", action_mode="delta").unwrapped
    try:
        obs, info = env.reset(seed=seed)
        policy.reset(seed)
        hist = [obs["state"]]
        for a in ctx["actions"]:
            policy(hist)
            obs, _, _, _, info = env.step(np.asarray(a, dtype=np.float32))
            hist.append(obs["state"])
        deltas = []
        for _ in range(horizon):
            pos_a = policy(hist)
            d = to_delta(pos_a, hist[-1][:2], nominal_backend)
            obs, _, _, _, info = env.step(d)
            hist.append(obs["state"])
            deltas.append(d)
        s_end = hist[-1]
        final_pose = np.array([s_end[4], s_end[5], np.arctan2(s_end[7], s_end[6])], dtype=np.float64)
        return np.asarray(deltas, dtype=np.float32), final_pose, float(info["coverage"])
    finally:
        env.close()


def _replay_in_world_model(
    wm,
    ctx: dict[str, np.ndarray],
    seqs: np.ndarray,
    backend: MujocoBackend,
) -> tuple[np.ndarray, np.ndarray]:
    """Replay all ``P`` action sequences open-loop from the identical start context ``ctx``.

    Uses the trailing ``k = wm.context`` context frames/actions/states so models with different
    context lengths (e.g., ``k = 2`` vs ``kit``'s ``k = 4``) hand over at the exact same step.
    Returns ``(final_block_poses (P, 3), final_coverages (P,))``.
    """
    k = int(wm.context)
    frames_k = ctx["frames"][-k:]
    acts_k = ctx["actions"][-(k - 1) :] if k > 1 else np.zeros((0, 2), dtype=np.float32)
    states_ctx = ctx["states"][-k:] if getattr(wm, "privileged", False) else None

    n_branches = len(seqs)
    if getattr(wm, "batched", False) and callable(getattr(wm, "reset_batch", None)):
        frames_b = np.repeat(frames_k[None], n_branches, axis=0)
        acts_b = np.repeat(acts_k[None], n_branches, axis=0)
        states_b = None if states_ctx is None else np.repeat(states_ctx[None], n_branches, axis=0)
        poses = np.asarray(wm.reset_batch(frames_b, acts_b, states_b), dtype=np.float64)[:, -1]
        for t in range(seqs.shape[1]):
            poses = np.asarray(wm.step_batch(np.ascontiguousarray(seqs[:, t], dtype=np.float32)), dtype=np.float64)
    else:
        final_list = []
        for seq in seqs:
            p = np.asarray(wm.reset(frames_k, acts_k, states_ctx), dtype=np.float64)[-1]
            for a in seq:
                p = np.asarray(wm.step(np.asarray(a, dtype=np.float32)), dtype=np.float64)
            final_list.append(p)
        poses = np.stack(final_list)

    block_poses = np.stack([_block_pose_xyyaw(p) for p in poses])
    covs = np.array(
        [
            float(coverage_of(backend, p[2:4], float(np.arctan2(p[5], p[4]))))
            if np.all(np.isfinite(p))
            else 0.0
            for p in poses
        ],
        dtype=np.float64,
    )
    return block_poses, covs


def _load_model_for_condition(model_key: str, condition: str, env_id: str, kit_dir: Path, params_path: Path):
    if model_key == "oracle":
        spec = CONDITION_SPECS[condition]["physics_reference_spec"]
        env_vars = {"MODO_ALLOW_PRIVILEGED": "1"} if ":" in spec else {}
    elif model_key == "frozen":
        spec, env_vars = "frozen", {}
    elif model_key == "kit":
        spec, env_vars = str(kit_dir / "world_model" / "wm.pt"), {}
    elif model_key == "exec_nominal":
        spec, env_vars = "benchmarks.phase1_exec_world_model:ExecNominalWorldModel", {}
    elif model_key == "exec_sysid":
        spec, env_vars = SYSID_SPEC_BY_CONDITION[condition], {}
    else:
        raise ValueError(f"Unknown model key {model_key!r}")

    with _scoped_env({**env_vars, "MODO_PHASE1_PARAMS_PATH": str(params_path)}):
        return load_world_model(spec, env_id=env_id)


def evaluate_condition_action_swap(
    condition: str,
    models: Sequence[str],
    policy_names: Sequence[str],
    seeds: Sequence[int],
    horizon: int,
    kit_dir: Path,
    params_path: Path,
) -> dict[str, Any]:
    """Run the cross-policy action-swap probe for one physical condition."""
    env_id = register_condition_env(condition)
    xml = scene_path(env_id)
    nominal_backend = MujocoBackend(xml_path=xml)
    policies = [make_policy(_policy_spec_for_name(name, kit_dir), xml_path=xml) for name in policy_names]

    # Load models up front to determine the maximum required context length (e.g., kit uses k=4).
    loaded_models = {
        mkey: _load_model_for_condition(mkey, condition, env_id, kit_dir, params_path) for mkey in models
    }
    ctx_k = max(2, *(int(wm.context) for wm in loaded_models.values()))

    # Collect shared start contexts and recorded delta-action sequences once per start state.
    per_seed_data: list[dict[str, Any]] = []
    for seed in seeds:
        ctx = _shared_context(seed, k=ctx_k, env_id=env_id, nominal_backend=nominal_backend)
        seqs, gt_poses, gt_covs = [], [], []
        for pol in policies:
            seq, pose, cov = _record_policy_delta_sequence(pol, seed, ctx, horizon, env_id, nominal_backend)
            seqs.append(seq)
            gt_poses.append(pose)
            gt_covs.append(cov)
        per_seed_data.append(
            {
                "seed": int(seed),
                "ctx": ctx,
                "seqs": np.stack(seqs),
                "gt_poses": np.stack(gt_poses),
                "gt_covs": np.asarray(gt_covs, dtype=np.float64),
            }
        )

    n_pol = len(policy_names)
    pair_indices = [(i, j) for i in range(n_pol) for j in range(i + 1, n_pol)]

    model_results: dict[str, Any] = {}
    for model_key in models:
        t0 = time.perf_counter()
        wm = loaded_models[model_key]
        gt_divs_cm: list[float] = []
        wm_divs_cm: list[float] = []
        div_abs_errs_cm: list[float] = []
        cov_delta_abs_errs: list[float] = []
        pair_sign_hits: list[int] = []
        spearmans: list[float] = []
        top1_hits: list[bool] = []
        regrets: list[float] = []
        per_pair_acc: dict[str, dict[str, list[float]]] = {
            f"{policy_names[i]}__vs__{policy_names[j]}": {
                "gt_div_cm": [],
                "wm_div_cm": [],
                "cov_delta_err": [],
            }
            for i, j in pair_indices
        }

        for item in per_seed_data:
            nominal_backend.reset(seed=item["seed"])
            wm_poses, wm_covs = _replay_in_world_model(wm, item["ctx"], item["seqs"], nominal_backend)
            gt_poses = item["gt_poses"]
            gt_covs = item["gt_covs"]

            rho = spearman(gt_covs, wm_covs)
            if np.isfinite(rho):
                spearmans.append(float(rho))
            # Tie-breaking against world model (worst true score among predicted argmax ties).
            top_idx = np.flatnonzero(wm_covs == wm_covs.max())
            pick = int(top_idx[int(np.argmin(gt_covs[top_idx]))])
            top1_hits.append(bool(gt_covs[pick] >= gt_covs.max() - TOP1_TIE_TOL))
            regrets.append(float(gt_covs.max() - gt_covs[pick]))

            for i, j in pair_indices:
                dg = _pose_distance_m(gt_poses[i], gt_poses[j]) * 100.0
                dw = _pose_distance_m(wm_poses[i], wm_poses[j]) * 100.0
                gt_divs_cm.append(dg)
                wm_divs_cm.append(dw)
                div_abs_errs_cm.append(abs(dw - dg))

                dc_gt = float(gt_covs[i] - gt_covs[j])
                dc_wm = float(wm_covs[i] - wm_covs[j])
                cde = abs(dc_wm - dc_gt)
                cov_delta_abs_errs.append(cde)
                if abs(dc_gt) > NEAR_TIE:
                    pair_sign_hits.append(int(np.sign(dc_wm) == np.sign(dc_gt)))

                pkey = f"{policy_names[i]}__vs__{policy_names[j]}"
                per_pair_acc[pkey]["gt_div_cm"].append(dg)
                per_pair_acc[pkey]["wm_div_cm"].append(dw)
                per_pair_acc[pkey]["cov_delta_err"].append(cde)

        mean_gt_div = float(np.mean(gt_divs_cm))
        mean_wm_div = float(np.mean(wm_divs_cm))
        sensitivity = float(mean_wm_div / mean_gt_div) if mean_gt_div > 1e-9 else None
        model_results[model_key] = {
            "world_model_name": getattr(wm, "name", model_key),
            "n_start_states": len(seeds),
            "n_swap_pairs_total": len(gt_divs_cm),
            "n_nontrivial_coverage_pairs": len(pair_sign_hits),
            "mean_gt_pose_divergence_cm": round(mean_gt_div, 3),
            "mean_wm_pose_divergence_cm": round(mean_wm_div, 3),
            "pose_divergence_mae_cm": round(float(np.mean(div_abs_errs_cm)), 3),
            "counterfactual_sensitivity_ratio": round(sensitivity, 4) if sensitivity is not None else None,
            "coverage_delta_mae": round(float(np.mean(cov_delta_abs_errs)), 4),
            "pairwise_sign_agreement": round(float(np.mean(pair_sign_hits)), 4) if pair_sign_hits else None,
            "mean_branch_spearman": round(float(np.mean(spearmans)), 4) if spearmans else None,
            "median_branch_spearman": round(float(np.median(spearmans)), 4) if spearmans else None,
            "states_with_branch_ranking": len(spearmans),
            "top1_hit_rate": round(float(np.mean(top1_hits)), 4),
            "mean_counterfactual_regret": round(float(np.mean(regrets)), 4),
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "per_pair_summary": {
                k: {
                    "gt_div_cm": round(float(np.mean(v["gt_div_cm"])), 2),
                    "wm_div_cm": round(float(np.mean(v["wm_div_cm"])), 2),
                    "cov_delta_mae": round(float(np.mean(v["cov_delta_err"])), 4),
                }
                for k, v in per_pair_acc.items()
            },
        }
        r = model_results[model_key]
        print(
            f"  [action-swap] cond={condition:<15s} model={model_key:<12s} "
            f"sens={r['counterfactual_sensitivity_ratio']}  div_mae={r['pose_divergence_mae_cm']:.2f}cm  "
            f"dcov_mae={r['coverage_delta_mae']:.3f}  pair_acc={r['pairwise_sign_agreement']}  "
            f"rho={r['mean_branch_spearman']}  regret={r['mean_counterfactual_regret']:.3f}",
            flush=True,
        )

    return {
        "condition": condition,
        "env_id": env_id,
        "context_frames_shared": ctx_k,
        "physics_reference": CONDITION_SPECS[condition]["physics_reference_description"],
        "models": model_results,
    }


def _fmt(val: float | None, digits: int = 3) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "n/a"
    return f"{val:.{digits}f}"


def format_action_swap_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Phase 1 Cross-Policy Action-Swap Counterfactual Evaluation",
        "",
        f"- **Start states:** {result['seeds']} standard dev starting states (`{result['first_seed']}-{result['first_seed'] + result['seeds'] - 1}`), horizon `{result['horizon']}`, Protocol 1.0 (`K = 2`).",
        "- **Mid-episode contact hand-over:** Explicitly deferred to follow-up extension.",
        f"- **Swapped policy families ({len(result['policies'])}):** {', '.join(f'`{p}`' for p in result['policies'])}.",
        "- **Locked test split (`900000-999999`):** Completely untouched.",
        "",
        "| Condition | Model | Physics Ref | Sensitivity (WM/GT) | Pose Div MAE (cm) | ΔCov MAE | Pair Sign Acc | Branch Spearman | Top-1 Hit | CF Regret |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cond, cdata in result["conditions"].items():
        ref_short = CONDITION_SPECS[cond]["physics_reference_name"]
        for mkey, r in cdata["models"].items():
            lines.append(
                f"| `{cond}` | `{mkey}` | `{ref_short}` "
                f"| {_fmt(r['counterfactual_sensitivity_ratio'])} | {_fmt(r['pose_divergence_mae_cm'], 2)} "
                f"| {_fmt(r['coverage_delta_mae'])} | {_fmt(r['pairwise_sign_agreement'])} "
                f"| {_fmt(r['mean_branch_spearman'])} | {_fmt(r['top1_hit_rate'])} "
                f"| {_fmt(r['mean_counterfactual_regret'])} |"
            )
    lines.append("")
    return "\n".join(lines)


def run_action_swap_suite(
    out_dir: Path,
    conditions: Sequence[str] = PHASE1_CONDITIONS,
    models: Sequence[str] = DEFAULT_MODELS,
    policy_names: Sequence[str] = ACTION_SWAP_POLICIES,
    seeds: int = 30,
    first_seed: int = DEV_FIRST_SEED,
    horizon: int = 150,
    kit_dir: Path | None = None,
    params_path: Path | None = None,
) -> dict[str, Any]:
    split_label = check_seed_range(first_seed, seeds, split=None)
    if split_label in ("test", "unlocked-test"):
        raise ValueError("Phase 1 action-swap runs must NOT touch the locked test split (900000-999999).")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_kit_dir = download_kit("mixed", "kit" in models, kit_dir)
    cal_path = Path(params_path) if params_path is not None else (out_dir / "calibrated_params.json")
    if not cal_path.exists():
        cal_path = DEFAULT_CALIBRATED_PARAMS_PATH

    seed_list = list(range(first_seed, first_seed + seeds))
    result: dict[str, Any] = {
        "schema": "phase1_action_swap_v1",
        "split": split_label,
        "first_seed": first_seed,
        "seeds": seeds,
        "horizon": horizon,
        "context": 2,
        "yaw_scale_m_per_rad": YAW_SCALE_M_PER_RAD,
        "near_tie_tol": NEAR_TIE,
        "policies": list(policy_names),
        "locked_test_split_untouched": True,
        "mid_episode_handover": False,
        "conditions": {},
    }

    for cond in conditions:
        print(f"\n=== Action-Swap Condition: {cond} ===", flush=True)
        result["conditions"][cond] = evaluate_condition_action_swap(
            condition=cond,
            models=models,
            policy_names=policy_names,
            seeds=seed_list,
            horizon=horizon,
            kit_dir=resolved_kit_dir,
            params_path=cal_path,
        )

    (out_dir / "action_swap_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (out_dir / "action_swap_summary.md").write_text(format_action_swap_markdown(result), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=Path("results/phase1_intervention"))
    ap.add_argument("--conditions", nargs="+", choices=list(PHASE1_CONDITIONS), default=list(PHASE1_CONDITIONS))
    ap.add_argument("--models", nargs="+", choices=list(DEFAULT_MODELS), default=list(DEFAULT_MODELS))
    ap.add_argument("--policies", nargs="+", default=list(ACTION_SWAP_POLICIES))
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--first-seed", type=int, default=DEV_FIRST_SEED)
    ap.add_argument("--horizon", type=int, default=150)
    ap.add_argument("--kit-dir", type=Path, default=None)
    ap.add_argument("--params-path", type=Path, default=None)
    args = ap.parse_args(argv)
    run_action_swap_suite(
        out_dir=args.out_dir,
        conditions=args.conditions,
        models=args.models,
        policy_names=args.policies,
        seeds=args.seeds,
        first_seed=args.first_seed,
        horizon=args.horizon,
        kit_dir=args.kit_dir,
        params_path=args.params_path,
    )
    print(f"\nPhase 1 action-swap counterfactual evaluation complete -> {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

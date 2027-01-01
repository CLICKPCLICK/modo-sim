# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Modo Fidelity Benchmark v0: does a world model rank policies the way physics does?

For every policy in a set (e.g. Diffusion Policy checkpoints of rising quality, plus
"random" and "hold" references) and every start seed:

* **ground truth**: run the policy in MuJoCo (``ModoPushT-v0``) for ``--horizon`` steps;
* **imagination**: start the world model from the same first ``context`` real frames and
  run the *same* policy closed-loop inside it. State-based policies observe the state
  read out of the imagined latents by the world model's probe.

Both runs are scored with the same function (target coverage of the T-block pose), so
the world model can be judged exactly: Spearman/Pearson correlation between imagined
and true policy scores, mean absolute gap, and MMRV (each policy's largest true score
gap to a misordered policy, averaged over all policies).

It also reports *replay fidelity*: each policy's true action sequence is replayed
open-loop in the world model and the imagined T-block position is compared with
MuJoCo's at the same step. Policies whose state distribution differs from the world
model's training data (``pusht_random``) should show larger errors (Hansen & Wang,
2026: hallucination is a data-coverage problem).

Work is kept in <out>.partial.sqlite3. Without --resume an existing partial file
is refused. --max-minutes stops after completed work, keeps the file and exits 3.

Usage:
    python benchmarks/fidelity.py --world-model runs/world_model/wm.pt \
        --policies runs/dp/dp_small_step*.pt --seeds 30 --horizon 150
"""

from __future__ import annotations

import argparse
import functools  # noqa: F401  (kept importable from here)
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence, TYPE_CHECKING, cast

import gymnasium as gym  # noqa: F401  (kept importable from here)
import mujoco
import numpy as np
import torch

import modo_sim  # noqa: F401
from modo_sim.neural.world_model import pose_to_state  # noqa: F401  (kept importable from here)
from modo_sim.env import scene_path
from modo_sim.physics.mujoco_backend import WORKSPACE_LIMIT, MujocoBackend  # noqa: F401  (kept importable from here)

from modo_sim.bench.resume import (
    Checkpoint, StoppedEarly, add_resume_options, bounded_jobs, code_identity, command, file_identity,
)
from modo_sim.bench.world_model_api import WorldModelAPI, load_world_model  # noqa: F401  (kept importable from here)

from modo_sim.bench.metrics import (  # noqa: F401  re-exported: these used to be defined here
    SUCCESS_COVERAGE, TRIVIAL_POLICIES, _average_ranks, auroc, core_metrics, kendall_tau_b, mmrv, p_better,
    pairwise_agreement, pearson, spearman,
)

from modo_sim.neural.velocity import VELOCITY_CHOICES, VELOCITY_ESTIMATORS, make_velocity_estimator  # noqa: E402

if TYPE_CHECKING:
    from modo_sim.neural.velocity import LinearVelocityEstimator  # noqa: F401  (kept importable from here)


# Moved to modo_sim.bench.policies and modo_sim.bench.protocol (issue #98); re-exported so imports keep working.
from modo_sim.bench.policies import (  # noqa: E402,F401
    POLICY_KINDS, STATEFUL_KINDS, BCPolicyWrapper, DiffusionPolicyWrapper, ExpertPolicy, HeldOutPolicy, HoldPolicy,
    Policy, RandomPolicy, _file_sha256, _scripted_sources, _source_digest, clone_policy, make_policy,
    scripted_source_hash, to_delta,
)
from modo_sim.bench.protocol import (  # noqa: E402,F401
    BENCHMARK_MUJOCO, GOAL_ENVS, PROTOCOL_VERSION, PROTOCOLS, GroundTruth, _all_finite, _check_frames, _finite_fill,
    _ground_truth_key, _planner_backends, cached_ground_truth, coverage_of, episode_target, reset_policy,
    run_ground_truth, run_imagined, run_imagined_batch, set_backend_target,
)
from modo_sim.bench.constants import PROTOCOL_VELOCITY  # noqa: E402




def _git_commit() -> str:
    """The modo-sim commit the result came from, if the code runs from a git checkout."""
    import subprocess

    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _policy_row(name, gt_cov, wm_cov, gt_max, wm_max, replay_err, steps=None) -> dict:
    """One policy's result: means over start states plus the per-seed final coverages (for bootstrap CIs).

    ``steps`` (issue #473): per start state, the mean absolute error of the imagined coverage curve against physics
    over the imagined steps, and the step at which physics and the model first reach success (``horizon + 1`` if
    never). Rows from checkpoints written before #473 carry no step-level fields."""
    row = _policy_row_base(name, gt_cov, wm_cov, gt_max, wm_max, replay_err)
    if steps is not None and len(steps[0]) == len(gt_cov) and len(gt_cov):
        err, gs, ws = steps
        row |= {"step_coverage_abs_error": float(np.mean(err)),
                "step_coverage_abs_error_per_seed": [float(x) for x in err],
                "gt_steps_to_success_per_seed": [float(x) for x in gs],
                "wm_steps_to_success_per_seed": [float(x) for x in ws]}
    return row


def _policy_row_base(name, gt_cov, wm_cov, gt_max, wm_max, replay_err) -> dict:
    return {"policy": name, "gt_final_coverage": float(np.mean(gt_cov)), "wm_final_coverage": float(np.mean(wm_cov)),
            "gt_max_coverage": float(np.mean(gt_max)), "wm_max_coverage": float(np.mean(wm_max)),
            "replay_t_err_cm@10/50/100": [float(x) for x in np.mean(replay_err, 0)],
            "gt_final_coverage_per_seed": [float(x) for x in gt_cov],
            "wm_final_coverage_per_seed": [float(x) for x in wm_cov],
            # issue #238: the best coverage of each episode, for the optional "ever" verdict
            "gt_max_coverage_per_seed": [float(x) for x in gt_max],
            "wm_max_coverage_per_seed": [float(x) for x in wm_max]}


def bootstrap_ci(rows: list[dict], n_boot: int = 1000, seed: int = 0, level: float = 0.95,
                 exclude: Sequence[str] = ()) -> dict | None:
    """95% intervals for Spearman, MMRV and mean |gap| by resampling start states (the same
    resample for every policy). Returns None if the rows carry no per-seed values.

    ``exclude`` leaves policies out by name first: ``TRIVIAL_POLICIES`` gives the intervals that go with the
    core metrics Protocol 1.0 reports; then None if fewer than three policies are left."""
    if exclude:
        rows = [r for r in rows if r["policy"] not in set(exclude)]
        if len(rows) < 3:
            return None
    if not rows or any("gt_final_coverage_per_seed" not in r for r in rows):
        return None
    G = np.array([r["gt_final_coverage_per_seed"] for r in rows])
    W = np.array([r["wm_final_coverage_per_seed"] for r in rows])
    rng = np.random.default_rng(seed)
    n = G.shape[1]
    stats: dict[str, list[float]] = {"spearman": [], "mmrv": [], "mean_abs_gap": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        g, w = G[:, idx].mean(1), W[:, idx].mean(1)
        stats["spearman"].append(spearman(g, w) if np.std(w) > 0 and np.std(g) > 0 else np.nan)
        stats["mmrv"].append(mmrv(g, w))
        stats["mean_abs_gap"].append(float(np.abs(g - w).mean()))
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    dropped = {k: int(np.sum(np.isnan(v))) for k, v in stats.items()}  # undefined resamples, left out
    return {k: [float(np.nanpercentile(v, lo)), float(np.nanpercentile(v, hi))] for k, v in stats.items()} | {
        "n_boot": n_boot, "level": level, "n_dropped": dropped}


def physics_episode_equivalent_of_rows(rows: list[dict], n_rep: int = 200) -> dict | None:
    """``metrics.physics_episode_equivalent`` on the core pool of a result's rows.

    None without per-start-state scores, with fewer than three core policies, fewer than eight start
    states, or a world model that gives every start state the same score."""
    from modo_sim.bench.metrics import physics_episode_equivalent

    kept = [r for r in rows if r["policy"] not in set(TRIVIAL_POLICIES)]
    if len(kept) < 3 or any("gt_final_coverage_per_seed" not in r for r in kept):
        return None
    G = np.array([r["gt_final_coverage_per_seed"] for r in kept], dtype=float)
    W = np.array([r["wm_final_coverage_per_seed"] for r in kept], dtype=float)
    if G.shape[1] < 8 or np.all(W == W[:, :1]):
        return None
    r = physics_episode_equivalent(G, W, n_rep=n_rep, n_boot=100)
    return {"pee": r["pee"], "pee_lower_bound": r["pee_lower_bound"], "wm_spearman_half": r["wm_metric"],
            "physics_spearman_half": r["physics_curve"][-1], "n_rep": r["n_rep"], "pee_ci95": r["pee_ci95"],
            "crossing_probability": r["crossing_probability"]}


@torch.no_grad()
def evaluate_policy(spec: tuple, cfg: dict) -> dict:
    """Score one policy over all seeds, in physics and inside the world model.

    With ``cfg["profile"]`` the row also holds ``_profile``: wall time per component (``modo_sim.bench.profiling``);
    ``run_benchmark`` sums these into ``summary["profile"]`` and removes them from the rows.
    """
    if not cfg.get("profile"):
        return _evaluate_policy(spec, cfg)
    from modo_sim.bench import profiling

    def subclasses(c):
        out = [c]
        for s in c.__subclasses__():
            out += subclasses(s)
        return out

    # Load both once outside the timer to learn their classes (some are imported only when first made).
    env_id = cfg.get("env_id", "ModoPushT-v0")
    wm_class = type(load_world_model(cfg["world_model"], env_id=env_id))
    pol_class = type(make_policy(spec, cfg.get("policy_xml") or scene_path(env_id)))
    targets = profiling.targets_for([pol_class] + subclasses(Policy), wm_class)
    targets += [(c, m, "world_model") for c in subclasses(WorldModelAPI) for m in profiling.WORLD_MODEL_METHODS
                if m in vars(c)]
    prof = profiling.Profile()
    with profiling.patched(targets, prof):
        t0 = time.perf_counter()
        row = _evaluate_policy(spec, {**cfg, "_profile": prof})
        total = time.perf_counter() - t0
    prof.seconds["other"] = max(0.0, total - sum(prof.seconds.values()))
    prof.calls["other"] = 1
    prof.total += total
    row["_profile"] = prof.to_dict()
    return row


def _evaluate_policy(spec: tuple, cfg: dict) -> dict:
    # no_grad as a decorator, not torch.set_grad_enabled(False): run_benchmark() may run in the caller's process
    if cfg.get("single_thread"):
        torch.set_num_threads(1)
    env_id = cfg.get("env_id", "ModoPushT-v0")
    xml = scene_path(env_id)
    wm = load_world_model(cfg["world_model"], env_id=env_id)
    if cfg.get("camera"):   # issue #465: the world model sees its context frames through a camera model
        from modo_sim.real.camera import CameraModel, CameraWorldModel

        wm = cast(WorldModelAPI, CameraWorldModel(wm, CameraModel.from_dict(cfg["camera"])))
    # A planning policy (the scripted expert) plans on its own scene; by default the task's.
    pxml = cfg.get("policy_xml") or xml
    pol = make_policy(spec, pxml)
    if cfg.get("policy_xml") and spec[0] in ("expert", "cem"):  # a different planner scene is a different policy
        setattr(pol, "_fingerprint", f"{pol.name}|planner:{_file_sha256(pxml)[:12]}")  # noqa: B010
    start = int(cfg.get("start", 0))
    backend = MujocoBackend(xml_path=xml)
    matched, horizon, in_step = cfg["matched"], cfg["horizon"], cfg.get("in_step", False)
    cache = Path(cfg["gt_cache"]) if cfg["gt_cache"] else None
    gt_cov, wm_cov, gt_max, wm_max, replay_err = [], [], [], [], []
    ood_states: dict[int, np.ndarray] = {}    # issue #472: physics states already in hand, by seed
    step_err: list[float] = []
    gt_steps: list[float] = []
    wm_steps: list[float] = []
    vel_est: Any = None
    if cfg.get("velocity", "diff") == "learned":
        from modo_sim.neural.velocity import LinearVelocityEstimator

        vel_est = LinearVelocityEstimator.load()
    elif cfg.get("velocity", "diff") in VELOCITY_ESTIMATORS:
        vel_est = make_velocity_estimator(cfg["velocity"], backend.dt * 10)
    elif cfg.get("velocity", "diff") == "controller":
        from modo_sim.neural.velocity import ControllerVelocityEstimator

        vel_est = ControllerVelocityEstimator(xml_path=xml)
    checkpoint = Checkpoint(cfg["checkpoint"], cfg.get("deadline")) if cfg.get("checkpoint") else None
    prefix = str(cfg.get("policy_index", 0))
    prof = cfg.get("_profile")

    arm_view = None
    occlusion: dict[int, float] = {}
    if cfg.get("view") == "arm":   # issue #467: context frames drawn with the SO-ARM100 in view
        from modo_sim.bench.arm_view import ArmView

        arm_view = ArmView()

    def ood_row(row: dict) -> dict:
        """Add ``ood_score`` (issue #472) from the physics states of every start state."""
        if not cfg.get("ood_data"):
            return row
        from modo_sim.bench.ood import reference

        ref = reference(cfg["ood_data"])
        states = [ood_states[sd] if sd in ood_states else get_gt(sd)[0] for sd in seeds]
        row["ood_score"] = float(np.mean([ref.score(st) for st in states]))
        return row

    def get_gt(seed):
        key = f"{prefix}:gt:{seed}"
        gt = checkpoint.get_arrays(key) if checkpoint else None
        if gt is None:
            if prof is not None:
                prof.count("ground_truth_episodes")
            gt = cached_ground_truth(cache, pol, seed, horizon, wm.context, matched, backend, env_id=env_id,
                                     keep_frames=max(8, start + wm.context))
            if checkpoint:
                checkpoint.put_arrays(key, *gt)
        if arm_view is not None:   # the stored ground truth keeps Push-T's frames; only the model's input changes
            states, frames = gt[0], gt[1]
            h, w = frames.shape[1:3]
            arm_frames, occ = arm_view.frames(states[:len(frames)], width=w, height=h)
            occlusion[seed] = float(np.mean(occ[start:start + wm.context]))
            gt = (states, arm_frames, *gt[2:])
        return gt

    from modo_sim.bench.metrics import success_coverage

    thr = success_coverage(env_id)

    def steps_to_success(curve, n_steps):
        """Step at which coverage first reaches the success threshold (1-based); ``horizon + 1`` if never."""
        hit = np.flatnonzero(np.asarray(curve) >= thr)
        return float(horizon - n_steps + hit[0] + 1) if hit.size else float(horizon + 1)

    def metrics(gt, ci, pr, nonfinite):
        states, _, _, _, cov = gt
        err = np.linalg.norm(pr[:, 2:4] - states[start: start + len(pr), 4:6], axis=1) * 100
        # issue #473: the imagined curve covers the steps after the hand-over; align it with physics at the end
        c = np.asarray(ci, dtype=float)
        g = np.asarray(cov, dtype=float)[-len(c):]
        return (cov[-1], ci[-1], cov.max(), ci.max(), [err[min(h, len(err) - 1)] for h in (10, 50, 100)],
                bool(nonfinite), float(np.mean(np.abs(c - g))), steps_to_success(g, len(c)),
                steps_to_success(c, len(c)))

    def add(row):
        g, w, gm, wm_, err, nf, *step = row
        if len(step) == 3:   # checkpoints written before issue #473 have no step-level values
            for out, v in zip((step_err, gt_steps, wm_steps), step):
                out.append(float(np.asarray(v)[()]))
        gt_cov.append(np.asarray(g)[()])
        wm_cov.append(np.asarray(w)[()])
        gt_max.append(np.asarray(gm)[()])
        wm_max.append(np.asarray(wm_)[()])
        replay_err.append(err)
        return int(nf)

    seeds = (list(cfg["seed_list"]) if cfg.get("seed_list")    # issue #437: an explicit set of start states
             else list(range(cfg["first_seed"], cfg["first_seed"] + cfg["seeds"])))

    def with_view(row):
        if arm_view is not None:   # the occlusion of every start state, also those restored from a checkpoint
            for sd in seeds:
                if sd not in occlusion:
                    get_gt(sd)
            row["occlusion_per_seed"] = [occlusion[sd] for sd in seeds]
            arm_view.close()
        return row

    if cfg.get("batch") and getattr(wm, "batched", False):
        if prof is not None:
            prof.batch_sizes.add(len(seeds))
        # Keep exactly the same full batch size and ordering on resume.
        key = f"{prefix}:batch"
        saved = checkpoint.get_arrays(key) if checkpoint else None
        if saved is None:
            gts = [get_gt(sd) for sd in seeds]
            ood_states.update({sd: g[0] for sd, g in zip(seeds, gts)})
            pols = [pol] + [clone_policy(spec, pol, pxml) for _ in seeds[1:]]
            targets = [episode_target(env_id, sd) for sd in seeds]
            coverage_key = f"{prefix}:batch-closed-loop"
            coverage = checkpoint.get_arrays(coverage_key) if checkpoint else None
            if coverage is None:
                nf_c: Any = []
                _, ci = run_imagined_batch(pols, wm, gts, seeds, horizon, backend, matched=matched, vel_est=vel_est,
                                           in_step=in_step, start=start, targets=targets, nonfinite=nf_c)
                if checkpoint:
                    checkpoint.put_arrays(coverage_key, np.asarray(nf_c), *ci)
            else:
                nf_c, *ci = coverage
            nf_r: list[Any] = []
            poses_r, _ = run_imagined_batch(pols, wm, gts, seeds, horizon, backend, replay=True, matched=matched,
                                            start=start, targets=targets, nonfinite=nf_r)
            saved = tuple(np.asarray(x) for x in zip(*(metrics(g, c_im, pr, a or b)
                          for g, c_im, pr, a, b in zip(gts, ci, poses_r, nf_c, nf_r))))
            if checkpoint:
                checkpoint.put_arrays(key, *saved)
        n_nonfinite = sum(add(row) for row in zip(*saved))
        return ood_row(with_view(_with_nonfinite(_policy_row(pol.name, gt_cov, wm_cov, gt_max, wm_max, replay_err,
                                                             (step_err, gt_steps, wm_steps)), n_nonfinite)))

    n_nonfinite = 0
    for seed in seeds:
        key = f"{prefix}:imag:{seed}"
        saved = checkpoint.get_arrays(key) if checkpoint else None
        if saved is None:
            g = get_gt(seed)
            states, frames, actions, deltas, _ = g
            ood_states[seed] = states
            dl = deltas if matched else None
            target = episode_target(env_id, seed)
            coverage_key = f"{prefix}:closed-loop:{seed}"
            coverage = checkpoint.get_arrays(coverage_key) if checkpoint else None
            nf: list[Any] = []
            if coverage is None:
                _, ci_s = run_imagined(pol, wm, states, frames, actions, seed, horizon, backend, gt_deltas=dl,
                                     vel_est=vel_est, in_step=in_step, start=start, target=target, nonfinite=nf)
                closed_nf = bool(nf)
                if checkpoint:
                    checkpoint.put_arrays(coverage_key, ci_s, np.asarray(closed_nf))
            else:
                ci_s, closed_nf = coverage
            poses_s, _ = run_imagined(pol, wm, states, frames, actions, seed, horizon, backend, replay=True,
                                      gt_deltas=dl, start=start, target=target, nonfinite=nf)
            saved = tuple(np.asarray(x) for x in metrics(g, ci_s, poses_s, closed_nf or bool(nf)))
            if checkpoint:
                checkpoint.put_arrays(key, *saved)
        n_nonfinite += add(saved)
    return ood_row(with_view(_with_nonfinite(_policy_row(pol.name, gt_cov, wm_cov, gt_max, wm_max, replay_err,
                                                         (step_err, gt_steps, wm_steps)), n_nonfinite)))


def _with_nonfinite(row: dict, n: int) -> dict:
    """Record episodes the world model ended with a non-finite pose (the field is absent when there were none)."""
    if n:
        row["nonfinite_episodes"] = int(n)
    return row


def _indexed_policy(index, spec, cfg):
    return index, evaluate_policy(spec, cfg)


def _print_row(row: dict, t0: float) -> None:
    print(f"{row['policy']:28s} GT cov {row['gt_final_coverage']:.3f}  WM cov {row['wm_final_coverage']:.3f}  "
          f"replay err cm {np.round(row['replay_t_err_cm@10/50/100'], 1)}  ({(time.perf_counter() - t0) / 60:.1f} min)",
          flush=True)


def main() -> None:
    """Command line: ``python benchmarks/fidelity.py --world-model ... --out result.json`` (see ``--help``)."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--world-model", required=True,
                   help="wm.pt checkpoint, 'oracle', 'oracle-true-velocity', 'oracle-noisy-velocity[:SCALE]', 'oracle-readout', 'frozen', package.module:Class, or frames:package.module:Class (an image model, read with the standard pose reader) "
                        "(see world_model_api.py)")
    p.add_argument("--env-id", default="ModoPushT-v0", help="Task: ModoPushT-v0, ModoPushL-v0 or ModoPushTPosts-v0.")
    p.add_argument("--policies", type=Path, nargs="*", default=[], help="Diffusion Policy checkpoints")
    p.add_argument("--bc-policies", type=Path, nargs="*", default=[],
                   help="Behaviour-cloning checkpoints from training/train_bc.py (a third policy family).")
    p.add_argument("--ppo-policies", type=Path, nargs="*", default=[],
                   help="PPO snapshots (.zip) from python -m modo_sim.bench.ppo_policy (a reinforcement-learning family).")
    p.add_argument("--expert-eps", type=float, nargs="*", default=[],
                   help="Add the scripted-expert policy family at these noise levels, e.g. 0 0.25 0.5 0.75.")
    p.add_argument("--insertctl-eps", type=float, nargs="*", default=[],
                   help="ModoInsert-v0: the insertion feedback controller (a policy family) at these noise levels.")
    p.add_argument("--cem-eps", type=float, nargs="*", default=[],
                   help="Held-out family: a cross-entropy-method planner (modo_sim.policies.heldout) at these noise "
                        "levels; never in any world model's training data.")
    p.add_argument("--chase-eps", type=float, nargs="*", default=[],
                   help="Held-out family: a reactive chase rule that uses only the current state, at these noise levels.")
    p.add_argument("--no-references", action="store_true", help="Skip the random/hold reference policies.")
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--first-seed", type=int, default=200_000)
    p.add_argument("--split", choices=["dev", "test"], default=None,
                   help="Start states: dev (from 200000, for tuning) or the locked test set (from 900000, for a paper "
                        "run; needs --log-test-use). Without it, --first-seed decides, as before.")
    p.add_argument("--log-test-use", default=None, help="Why the locked test start states are opened (logged).")
    p.add_argument("--horizon", type=int, default=150)
    p.add_argument("--out", type=Path, default=Path("fidelity_results.json"))
    p.add_argument("--protocol", choices=list(PROTOCOLS), default="1.0",
                   help="1.0 (default, Fidelity Protocol 1.0): physics executes the same <=2 cm delta commands the "
                        "world model receives and the policy continues from the physics context without restarting "
                        "(the v0.2 rollouts), with core (anchor-free) metrics in the summary; v0.2: the same rollouts "
                        "without the 1.0 label; matched: legacy protocol v0.1 (the policy restarts when imagination "
                        "begins), kept for stored results; v0: physics executes raw position targets")
    p.add_argument("--workers", type=int, default=1, help="Evaluate this many policies in parallel processes.")
    p.add_argument("--shift", choices=["slippery", "sticky", "heavy"], default=None,
                   help="Physics shift for Push-T only; uses one worker, as modo-eval does.")
    add_resume_options(p)
    p.add_argument("--bootstrap", type=int, default=1000,
                   help="Bootstrap resamples of the start states for 95%% intervals in summary['ci95'] (0: off).")
    p.add_argument("--bias", action="store_true",
                   help="Add a per-policy bias test (summary['bias']): paired bootstrap over start states, Holm-adjusted.")
    p.add_argument("--batch", action="store_true",
                   help="Roll out all seeds of a policy together when the world model supports it (batched = True).")
    p.add_argument("--camera", type=Path, default=None,
                   help="Camera model JSON (modo_sim.real.camera, issue #465): the world model sees its context frames "
                        "through this camera (exposure, blur, noise, JPEG) instead of clean renders.")
    p.add_argument("--velocity", choices=VELOCITY_CHOICES, default="diff",
                   help="How policies inside the world model get velocities: one-step finite difference of the "
                        "predicted poses (diff, default), modo_sim.neural.velocity.LinearVelocityEstimator (learned), "
                        "a Savitzky-Golay fit over the last 3 poses (sg), a constant-velocity Kalman filter (kalman), or the "
                        "pusher's velocity from the known position controller and the executed actions (controller; "
                        "block velocity by finite difference).")
    p.add_argument("--gt-cache", type=Path, default=None,
                   help="Directory to cache ground-truth rollouts in, shared across world models.")
    p.add_argument("--profile", action="store_true",
                   help="Record wall time per component (physics, rendering, policy, world model, pose reading, cache, "
                        "result writing) in summary.profile. Machine-specific; the scores do not change.")
    p.add_argument("--view", choices=("pusher", "arm"), default="pusher",
                   help="arm: the world model's context frames show the SO-ARM100 holding the pusher, which can hide "
                        "part of the T (physics unchanged); the summary reports fidelity per occlusion level.")
    p.add_argument("--repeats", type=int, default=0,
                   help="Also run each (policy, start state) K more times with the block moved by under a millimetre; "
                        "rows get gt_success_prob_per_seed and the summary soft_verdicts (Brier score, calibration).")
    p.add_argument("--estimate", action="store_true",
                   help="Time a short pilot of every policy, print the estimated run time and exit without writing "
                        "anything (exit code 3 if the estimate is over --time-limit).")
    p.add_argument("--time-limit", type=float, default=None, metavar="MINUTES",
                   help="Warn when the estimated run time is over this many minutes (default: --max-minutes). "
                        "Without --estimate the pilot runs first and the run continues after the warning.")
    args = p.parse_args()
    deadline = time.monotonic() + 60*args.max_minutes if args.max_minutes is not None else None
    env_id = args.env_id
    if args.shift:
        if env_id != "ModoPushT-v0":
            p.error("--shift is available for ModoPushT-v0 only")
        from modo_sim.bench.shift import register_shift

        env_id = register_shift(args.shift)
        args.workers = 1
    from modo_sim.bench.splits import resolve_first_seed

    first_seed = resolve_first_seed(args.split, args.first_seed, args.log_test_use, label=str(args.out),
                                    n_seeds=args.seeds)
    from modo_sim.physics.mujoco_backend import DEFAULT_SCENE_PATH

    wm_input = file_identity(args.world_model)
    if args.world_model.startswith("hf://"):
        from modo_sim.bench.hub import download

        wm_input = file_identity(download(args.world_model))
    settings = {"kind": "fidelity",
                **{k: v for k, v in vars(args).items() if k not in ("resume", "out", "workers", "max_minutes", "profile", "view", "repeats", "camera")},
                "first_seed": first_seed, "env_id": env_id, "world_model": wm_input,
                "policies": [file_identity(c) for c in args.policies],
                "bc_policies": [file_identity(c) for c in args.bc_policies],
                "ppo_policies": [file_identity(c) for c in args.ppo_policies],
                "scene": file_identity(scene_path(env_id) or DEFAULT_SCENE_PATH),
                "mujoco": mujoco.__version__, "modo": modo_sim.__version__, "torch": torch.__version__,
                "numpy": np.__version__, "code": code_identity(), "commit": _git_commit()}
    bench_kwargs = dict(policies=args.policies, bc_policies=args.bc_policies,
                        expert_eps=args.expert_eps, references=not args.no_references, seeds=args.seeds,
                        cem_eps=args.cem_eps, chase_eps=args.chase_eps,
                        extra_specs=[("insertctl", e) for e in args.insertctl_eps]
                        + [("ppo", str(x)) for x in args.ppo_policies],
                        first_seed=first_seed, horizon=args.horizon, protocol=args.protocol,
                        workers=args.workers, bootstrap=args.bootstrap, batch=args.batch, velocity=args.velocity,
                        gt_cache=args.gt_cache, env_id=env_id, split=args.split)
    if args.camera is not None:
        cam = json.loads(Path(args.camera).read_text())
        bench_kwargs["camera"] = cam.get("model", cam)
        settings["camera"] = file_identity(args.camera)   # a changed camera file is not resumed from an old checkpoint
    if args.view != "pusher":
        bench_kwargs["view"] = args.view
        settings["view"] = args.view   # only when set, so checkpoints of standard runs still resume
    if args.repeats:
        bench_kwargs["repeats"] = args.repeats
        settings["repeats"] = args.repeats   # only when set, so checkpoints of standard runs still resume
    limit = args.time_limit if args.time_limit is not None else args.max_minutes
    if args.estimate or args.time_limit is not None:   # issue #479
        from modo_sim.bench.estimate import format_estimate

        est = run_benchmark(args.world_model, **bench_kwargs, verbose=False, estimate=True)["estimate"]
        print(format_estimate(est, limit), file=sys.stdout if args.estimate else sys.stderr, flush=True)
        if args.estimate:
            sys.exit(3 if est.over(limit) else 0)
    checkpoint = Checkpoint.start(args.out, settings, args.resume, deadline)
    try:
        result = run_benchmark(args.world_model, **bench_kwargs, checkpoint=checkpoint, profile=args.profile)
    except StoppedEarly:
        checkpoint.stop(args.max_minutes)
    result["summary"]["first_seed"] = first_seed  # the start states are first_seed .. first_seed + seeds - 1
    if args.bias:   # opt-in: without the flag the result is unchanged
        from modo_sim.bench.metrics import bias_lines, policy_bias

        result["summary"]["bias"] = policy_bias(result["policies"])
        print("\n".join(bias_lines(result["summary"]["bias"])))
    if args.profile:   # serialising the result is timed on a copy; the final write cannot time itself
        t = time.perf_counter()
        json.dumps(result, indent=2)
        result["summary"]["profile"]["result_writing_seconds"] = round(time.perf_counter() - t, 6)
        result["summary"]["profile"]["resumed"] = bool(args.resume)
    print(json.dumps(result["summary"], indent=2))
    t = time.perf_counter()
    checkpoint.finish(args.out, result, indent=2)
    if args.profile:
        print(f"result written in {time.perf_counter() - t:.3f} s")


def run_benchmark(world_model: str, policies: Sequence[str | Path] = (), bc_policies: Sequence[str | Path] = (),
                  expert_eps: Sequence[float] = (), references: bool = True,
                  cem_eps: Sequence[float] = (), chase_eps: Sequence[float] = (),
                  extra_specs: Sequence[tuple] = (),
                  seeds: int = 30, first_seed: int = 200_000, horizon: int = 150, protocol: str = "1.0",
                  workers: int = 1, bootstrap: int = 1000, batch: bool = False, velocity: str = "diff",
                  gt_cache: Path | str | None = None, env_id: str = "ModoPushT-v0",
                  start: int = 0, policy_xml: str | None = None, split: str | None = None,
                  verbose: bool = True, checkpoint: Checkpoint | None = None, profile: bool = False,
                  estimate: bool = False, camera: dict | None = None, view: str = "pusher",
                  ood_data: str | Path | None = None, repeats: int = 0,
                  seed_list: Sequence[int] | None = None) -> dict:
    """Run the Fidelity Benchmark and return ``{"summary": ..., "policies": [...]}`` (what ``--out`` writes).

    ``world_model`` is a ``wm.pt`` path, ``"oracle"``, ``"oracle-true-velocity"``, ``"frozen"`` or
    ``package.module:Class``. ``policies`` and ``bc_policies`` are checkpoint paths; ``expert_eps``,
    ``cem_eps`` and ``chase_eps`` are noise levels in [0, 1] for the scripted policies; ``extra_specs`` are further
    ``make_policy`` spec tuples (for example ``("sched", "ramp", 1.0)`` or ``("mpc", 64, 16)``); ``references`` adds
    ``random`` and ``hold``. Every policy runs from start states ``first_seed`` .. ``first_seed + seeds - 1``
    for ``horizon`` steps of 20 ms. ``protocol`` is ``"1.0"``, ``"v0.2"``, ``"matched"`` (v0.1) or ``"v0"``;
    ``start`` hands over to the world model that many steps into the episode. ``bootstrap`` is the number
    of start-state resamples for the 95% intervals (0 = none). Coverage values in the result are in [0, 1].
    Set ``verbose=False`` to omit per-policy progress and send warnings to stderr. ``profile=True`` adds
    ``summary["profile"]``: machine-specific wall time per component (``modo_sim.bench.profiling``); the scores do
    not change. ``estimate=True`` runs only a short pilot of every policy and returns ``{"estimate": Estimate}``
    (``modo_sim.bench.estimate``) without writing anything. ``view="arm"`` (issue #467) gives the world model its
    context frames drawn in the SO-ARM100 scene, with the arm over the pusher (``modo_sim.bench.arm_view``); physics
    is unchanged, each row gets ``occlusion_per_seed`` and the summary ``view`` and ``occlusion_levels``.
    ``repeats=K`` (issue #426) also runs every (policy, start state) K more times with the block moved by under a
    millimetre (``modo_sim.bench.soft_truth``): each row gets ``gt_success_prob_per_seed`` and the summary
    ``soft_verdicts`` (Brier score, expected agreement and calibration of the world model's verdicts against these
    probabilities); without it nothing changes.
    """
    if view not in ("pusher", "arm"):
        raise ValueError(f"view must be 'pusher' or 'arm', got {view!r}")
    if view == "arm" and env_id != "ModoPushT-v0":
        raise ValueError("view='arm' draws Push-T states in the SO-ARM100 scene; it needs env_id='ModoPushT-v0'")
    if int(repeats) < 0:
        raise ValueError("repeats must be 0 or more")
    if protocol not in PROTOCOLS:
        raise ValueError(f"protocol must be one of {sorted(PROTOCOLS)}, got {protocol!r}")
    from modo_sim.bench.splits import check_seed_range

    if seed_list is not None:   # issue #437: explicit start states (a difficulty level); they replace first_seed/seeds
        seed_list = sorted(int(x) for x in seed_list)
        if not seed_list or len(set(seed_list)) != len(seed_list):
            raise ValueError("seed_list must hold distinct start states")
        first_seed, seeds = seed_list[0], len(seed_list)
        check_seed_range(seed_list[0], seed_list[-1] - seed_list[0] + 1, split)
    split_used = check_seed_range(first_seed, seeds, split)   # refuses unlogged locked test start states
    matched, in_step = PROTOCOLS[protocol]
    if protocol in PROTOCOL_VELOCITY:  # issue #250: the draft Protocol 1.1 fixes the velocity channel
        fixed = PROTOCOL_VELOCITY[protocol]
        if velocity not in ("diff", fixed):
            raise ValueError(f"protocol {protocol} fixes the policy velocity channel to {fixed!r}; "
                             f"got velocity={velocity!r}")
        velocity = fixed
    specs: list[tuple] = [("dp", str(ck)) for ck in policies]
    specs += [("bc", str(ck)) for ck in bc_policies]
    specs += [("expert", e) for e in expert_eps]
    specs += [("cem", e) for e in cem_eps] + [("chase", e) for e in chase_eps]
    specs += [tuple(x) for x in extra_specs]
    if references:
        specs += [("random",), ("hold",)]
    if str(world_model).startswith("recorded:"):  # issue #435: a recording only scores the run it was made for
        from modo_sim.bench.recorded import RecordedWorldModel

        RecordedWorldModel(str(world_model)[len("recorded:"):], protocol=protocol, env_id=env_id, horizon=horizon)
    cfg = {"world_model": world_model, "seeds": seeds, "first_seed": first_seed,
           "horizon": horizon, "matched": matched, "in_step": in_step, "gt_cache": str(gt_cache) if gt_cache else None,
           "single_thread": workers > 1, "env_id": env_id, "batch": batch,
           "velocity": velocity, "start": int(start), "policy_xml": policy_xml}
    if seed_list is not None:
        cfg["seed_list"] = list(seed_list)
    if view != "pusher":
        cfg["view"] = view
    if profile:
        cfg["profile"] = True
    if camera:   # issue #465: context frames through a camera model (modo_sim.real.camera)
        cfg["camera"] = dict(camera)
    if ood_data:   # issue #472: score how far each policy's physics states are from the model's training data
        cfg["ood_data"] = str(ood_data)
    if estimate:   # issue #479: a pilot of every policy, then the estimate; nothing is written
        from modo_sim.bench.estimate import estimate_benchmark

        return {"estimate": estimate_benchmark(specs, cfg, workers)}

    t0 = time.perf_counter()
    if checkpoint:
        cfg.update(checkpoint=str(checkpoint.path), deadline=checkpoint.deadline, single_thread=True)
    indexed = [(i, spec, {**cfg, "policy_index": i}) for i, spec in enumerate(specs)]
    if workers > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        by_index = {}
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            for i, row in bounded_jobs(pool, _indexed_policy, indexed, workers,
                                       checkpoint.deadline if checkpoint else None):
                by_index[i] = row
                if verbose:
                    _print_row(row, t0)
        rows = [by_index[i] for i in range(len(specs))]
    else:
        rows = []
        threads = torch.get_num_threads()
        try:
            for _, spec, config in indexed:
                rows.append(evaluate_policy(spec, config))
                if verbose:
                    _print_row(rows[-1], t0)
        finally:
            if checkpoint:
                torch.set_num_threads(threads)
    run_seconds = time.perf_counter() - t0
    profiles = [r.pop("_profile") for r in rows if "_profile" in r]
    wm_loaded = load_world_model(world_model, env_id=env_id)
    wm_name = wm_loaded.name
    # a model that reports its own velocities (and is not the true-velocity oracle) feeds the policies with them
    model_velocity = (bool(getattr(wm_loaded, "predicts_velocity", False))
                      and not getattr(wm_loaded, "true_velocity", False))

    gt = np.array([r["gt_final_coverage"] for r in rows])
    im = np.array([r["wm_final_coverage"] for r in rows])
    summary = {
        "world_model": wm_name + ("+camera" if camera else "") + (f"+{velocity}_velocity" if velocity != "diff" else "") + ("+arm_view" if view == "arm" else ""),
        "env_id": env_id,
        **({"camera": dict(camera)} if camera else {}),   # absent otherwise: other results unchanged
        "protocol": protocol, "n_policies": len(rows), "seeds": seeds, "horizon": horizon,
        **({"start": int(start)} if start else {}),
        **({"first_seed": seed_list[0], "seed_list": list(seed_list)} if seed_list is not None else {}),
        **({"policy_xml": str(policy_xml)} if policy_xml else {}),
        **({"velocity_source": "model"} if model_velocity else {}),   # absent otherwise: other results unchanged
        "spearman": spearman(gt, im), "pearson": pearson(gt, im),
        "mean_abs_gap": float(np.abs(gt - im).mean()), "mmrv": mmrv(gt, im),
        "kendall_tau_b": kendall_tau_b(gt, im), "pairwise_agreement": pairwise_agreement(gt, im),
        "pairwise_agreement_tol0.02": pairwise_agreement(gt, im, 0.02),
        "metrics_version": "v0.8.1: Spearman and Kendall tie-aware; MMRV tie rule as documented in mmrv()",
        "protocol_version": PROTOCOL_VERSION[protocol],
        **({"velocity": velocity} if protocol in PROTOCOL_VELOCITY else {}),
        "core": {k: v for k, v in core_metrics(rows).items()},
        "command": command(),
    }
    if view == "arm":   # absent otherwise, so other result files are unchanged
        from modo_sim.bench.arm_view import occlusion_levels
        from modo_sim.bench.metrics import success_coverage

        summary["view"] = "arm"
        summary["occlusion_levels"] = occlusion_levels(rows, success=success_coverage(env_id))
    n_nonfinite = sum(r.get("nonfinite_episodes", 0) for r in rows)
    if n_nonfinite:  # absent when every rollout stayed finite, so such result files are unchanged
        summary["n_nonfinite_episodes"] = int(n_nonfinite)
        print(f"warning: the world model returned non-finite poses in {n_nonfinite} episodes; "
              "they are scored as fails", file=sys.stdout if verbose else sys.stderr, flush=True)
    try:
        from importlib.metadata import version

        summary["modo_version"] = version("modo-sim")
    except Exception:  # running from a source tree that is not installed
        summary["modo_version"] = "unknown"
    summary["git_commit"] = _git_commit()
    summary["split"] = split_used   # test, dev, custom or unlocked-test (modo_sim.bench.splits)
    # Physics can differ in the last digits between MuJoCo builds, enough to flip a contact-rich
    # episode, so record the versions that produced the ground truth.
    summary["mujoco_version"] = mujoco.__version__
    summary["mujoco_matches_benchmark"] = mujoco.__version__ == BENCHMARK_MUJOCO
    if mujoco.__version__ != BENCHMARK_MUJOCO:
        print(f"warning: MuJoCo {mujoco.__version__} is not the benchmark's pinned {BENCHMARK_MUJOCO} "
              "(pip install 'modo-sim[bench]'); physics outcomes can differ between builds",
              file=sys.stdout if verbose else sys.stderr, flush=True)
    summary["torch_version"] = torch.__version__
    from modo_sim.bench.environment import environment

    summary["environment"] = environment()  # issue #262: the full software and hardware record
    from modo_sim.bench.platform import collect_platform_info

    summary["platform"] = collect_platform_info()  # issue #641: compute platform and CPU capability
    try:
        import hashlib

        summary["world_model_sha256"] = hashlib.sha256(Path(world_model).read_bytes()).hexdigest()
    except (OSError, TypeError):  # "oracle", "frozen" or a package.module:Class
        summary["world_model_sha256"] = None
    if str(world_model).startswith("hf://"):  # issue #158: repo, path, revision and the downloaded file's hash
        from modo_sim.bench.hub import provenance

        summary.update(provenance(str(world_model)))
    ci = bootstrap_ci(rows, bootstrap) if bootstrap > 0 else None
    if ci is not None:
        summary["ci95"] = ci
    ci_core = bootstrap_ci(rows, bootstrap, exclude=TRIVIAL_POLICIES) if bootstrap > 0 else None
    if ci_core is not None:
        cast(dict, summary["core"])["ci95"] = ci_core
    from modo_sim.bench.verdicts import verdicts_from_rows

    from modo_sim.bench.metrics import success_coverage

    v = verdicts_from_rows(rows, "gt_final_coverage_per_seed", "wm_final_coverage_per_seed", success_coverage(env_id))
    if repeats:   # issue #426: soft ground truth; absent otherwise, so other result files are unchanged
        from modo_sim.bench.soft_truth import soft_verdict_metrics, success_probabilities

        if not matched:
            raise ValueError("repeats needs a matched protocol (1.0 or 0.1)")
        thr = success_coverage(env_id)
        rep_seeds = list(seed_list) if seed_list is not None else list(range(first_seed, first_seed + seeds))
        all_p, all_w = [], []
        for i, (spec, row) in enumerate(zip(specs, rows)):
            pol = make_policy(spec, policy_xml or scene_path(env_id))
            row["gt_success_prob_per_seed"] = success_probabilities(
                pol, rep_seeds, row["gt_final_coverage_per_seed"], horizon, int(repeats), thr, env_id,
                store=checkpoint, key=f"{i}")
            all_p += row["gt_success_prob_per_seed"]
            all_w += row["wm_final_coverage_per_seed"]
        summary["soft_verdicts"] = {"repeats": int(repeats), **soft_verdict_metrics(all_p, all_w, thr)}
    if v is not None:
        summary["verdicts"] = v
    if ood_data:   # issue #472: own key, only with ood_data
        from modo_sim.bench.ood import ood_summary

        summary["ood"] = ood_summary(rows, v)
        if success_coverage(env_id) != SUCCESS_COVERAGE:   # recorded only where a task has its own threshold
            summary["success_coverage"] = success_coverage(env_id)
    pee = physics_episode_equivalent_of_rows(rows)
    if pee is not None:
        cast(dict, summary["core"])["physics_episode_equivalent"] = pee
    from modo_sim.bench.metrics import pool_difficulty_of_rows

    difficulty = pool_difficulty_of_rows(rows)   # a new key; the existing summary keys are unchanged
    if difficulty is not None:
        summary["pool_difficulty"] = difficulty
    if profile:
        summary["profile"] = _profile_summary(profiles, run_seconds, workers, batch, gt_cache)
    return {"summary": summary, "policies": rows}


def _profile_summary(profiles: list[dict], run_seconds: float, workers: int, batch: bool, gt_cache) -> dict:
    """``summary["profile"]``: the policies' component times summed, with cache hits and the batch sizes."""
    import os

    from modo_sim.bench import profiling
    from modo_sim.bench.environment import environment

    total = profiling.Profile()
    for p in profiles:
        total.merge(p)
    d = total.to_dict()
    requested = d["counts"].pop("ground_truth_episodes", 0)
    rolled_out = d["components"].get("ground_truth_loop", {}).get("calls", 0)
    env = environment()
    return {
        "machine_specific": True,
        "note": "Wall-clock seconds on the machine below, exclusive per component (modo_sim.bench.profiling). "
                "With several workers the component times are summed over processes, so they can exceed "
                "wall_seconds. Compare runs only on the same machine.",
        "wall_seconds": round(run_seconds, 3),
        "evaluate_seconds": d["seconds"],
        "workers": int(workers), "batch": bool(batch), "batch_sizes": d["batch_sizes"],
        "ground_truth": {"episodes": requested, "rolled_out": rolled_out,
                         "cache_hits": requested - rolled_out if gt_cache else 0, "cache": bool(gt_cache)},
        "components": d["components"],
        "machine": {"cpu": env.get("cpu"), "cpu_count": os.cpu_count(), "gpu": env.get("gpu"), "os": env.get("os")},
    }


if __name__ == "__main__":
    main()

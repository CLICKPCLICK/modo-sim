# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Fidelity Benchmark on ModoPickPlace-v0: does a world model rank pick-and-place policies like physics?

For each policy in the pool (``modo_sim.env.pick_place.benchmark_policies``) and each start state:

* **ground truth**: run the policy in MuJoCo for ``horizon`` steps and score the final ``progress``;
* **imagination**: give the world model the first ``context`` real frames (produced by the same policy),
  then run the same policy closed-loop inside it. The policy sees the state read out of the imagined latents
  by the world model's probe (hand, finger opening, cube pose) plus the platform position, which never moves.

Protocol ``pick_place_v1`` (from 0.8.1): both rollouts stop at the first success, as a Gymnasium episode does.
Success in physics is the environment's own ``is_success`` (cube resting on the platform, gripper open). Inside
the world model the same rule is applied to the imagined state: cube over the platform at resting height,
fingers open wider than the cube, and the cube still between two imagined steps. The primary score is the
success rate; ``progress`` (how far the cube got towards its resting place) is kept as a secondary diagnostic.
Version 0.8.0 scored progress only, over a fixed 100 steps, and kept stepping after a success.

    python -m modo_sim.bench.pick_place_fidelity --world-model wm.pt --seeds 30 --out fid_pick_place.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np
import torch

from modo_sim.bench.fidelity import kendall_tau_b, mmrv, pairwise_agreement, spearman
from modo_sim.env.pick_place import (
    GOAL_Z,
    PAD_HALF,
    STAGES,
    ModoPickPlaceEnv,
    furthest_stage,
    stage_of,
    benchmark_policies,
    progress,
)
from modo_sim.bench.pick_place_api import PickPlaceWorldModelAPI, full_physics_state, load_pick_place_model
from modo_sim.neural.world_model import ModoWorldModel, preprocess_frames, to_tensor

FIRST_SEED = 100_000  # start states the training data never used (data seeds start at 0)
PROTOCOL = "pick_place_v1"


def imagined_success(state: np.ndarray, prev: np.ndarray) -> bool:
    """The environment's success rule applied to an imagined state (see the module docstring)."""
    cube, target = state[4:7], state[11:13]
    on_pad = np.linalg.norm(cube[:2] - target) < PAD_HALF - 0.005 and abs(cube[2] - GOAL_Z) < 0.006
    released = state[3] > 0.03  # fingers 3 cm open: grasping holds them at 1.8-2.6 cm, release opens them to 3.7+
    still = np.linalg.norm(cube - prev[4:7]) < 0.008  # under 8 mm between steps (the settling cube moves about 6)
    return bool(on_pad and released and still)


def _new_policy(make, seed):
    pol = make(seed)
    if hasattr(pol, "reset"):
        pol.reset()
    return pol


def ground_truth(make: Callable[[int], Callable[[np.ndarray], np.ndarray]], seed: int, horizon: int, context: int,
                 env: ModoPickPlaceEnv) -> dict:
    """Run one policy in MuJoCo from ``seed``, stopping at the first success or after ``horizon`` steps.

    ``make(seed)`` builds the policy, which maps the 13-D state to a 4-D action in [-1, 1]. Returns the
    start state (13,), the first ``context`` frames (K, H, W, 3) uint8 and states (K, 13), the K-1 actions
    between them, the final progress in [0, 1], ``success``, ``first_success`` (step number or None),
    ``steps``, ``lifted`` and the final state (13,). Positions in the state are in metres.
    """
    obs, info = env.reset(seed=seed)
    pol = _new_policy(make, seed)
    start = obs["state"].copy()
    frames, states, actions = [obs["rgb"]], [obs["state"]], []
    first_success, steps = None, 0
    sim_state = full_physics_state(env.model, env.data) if context == 1 else None
    stage = stage_of(obs["state"])
    for t in range(horizon):
        a = pol(obs["state"])
        obs, _, terminated, _, info = env.step(a)
        steps += 1
        stage = max(stage, stage_of(obs["state"]))
        actions.append(a)
        if t < context - 1:
            frames.append(obs["rgb"])
            states.append(obs["state"])
            if t == context - 2:
                sim_state = full_physics_state(env.model, env.data)
        if terminated:  # stop at the first success, as a Gymnasium episode does
            first_success = t + 1
            break
    return {"start": start, "frames": np.stack(frames[:context]), "states": np.stack(states[:context]),
            "actions": np.stack(actions[: context - 1]), "progress": info["progress"],
            "success": bool(info["is_success"]), "first_success": first_success, "steps": steps,
            "lifted": bool(info["lifted"]), "final_state": obs["state"], "sim_state": sim_state,
            "stage": stage}


def success_in_context(gt: dict, context: int) -> dict | None:
    """If physics succeeded before the world model's context was complete, there is nothing to imagine: the
    world model is never asked, and the start counts as a shared success (flagged ``in_context``)."""
    if gt["first_success"] is not None and gt["first_success"] < context:
        return {"progress": gt["progress"], "success": True, "first_success": gt["first_success"],
                "final_state": gt["final_state"], "in_context": True, "stage": gt.get("stage", 0)}
    return None


def imagined_api(make: Callable[[int], Callable[[np.ndarray], np.ndarray]], seed: int, gt: dict,
                 wm: PickPlaceWorldModelAPI, horizon: int) -> dict:
    """``imagined`` for a model that implements ``PickPlaceWorldModelAPI`` (outside models, the oracle)."""
    K = wm.context
    pol = _new_policy(make, seed)
    for s in gt["states"][:-1]:          # replay the context steps so stateful policies are in step
        pol(s)
    target = gt["start"][11:13]
    priv = {"states": gt["states"], "sim_state": gt["sim_state"]} if wm.privileged else {}
    state = np.asarray(wm.reset(gt["frames"], gt["actions"], target, **priv)[-1], np.float32)
    first_success = None
    stage = furthest_stage(gt["states"])  # the real context frames count too
    for t in range(K - 1, horizon):
        prev = state
        state = np.asarray(wm.step(pol(state)), np.float32)
        state[11:13] = target            # the platform does not move
        stage = max(stage, stage_of(state))
        if imagined_success(state, prev):
            first_success = t + 1
            break
    return {"progress": progress(state, gt["start"]), "success": first_success is not None,
            "first_success": first_success, "final_state": state, "stage": stage}


@torch.no_grad()
def imagined(make: Callable[[int], Callable[[np.ndarray], np.ndarray]], seed: int, gt: dict, wm: ModoWorldModel,
             horizon: int, device: str) -> dict:
    """Run the same policy closed loop inside ``wm``, starting from the context in ``gt`` (``ground_truth``).

    Success inside the world model is the same rule applied to the imagined state. Returns ``progress`` in
    [0, 1], ``success``, ``first_success`` (step number or None) and the final imagined state (13,).
    """
    K = wm.cfg.context
    pol = _new_policy(make, seed)
    for s in gt["states"][:-1]:          # replay the context steps so stateful policies are in step
        pol(s)
    z = wm.encoder(to_tensor(torch.from_numpy(preprocess_frames(gt["frames"], wm.cfg.image_size))).to(device))[None]
    acts = torch.from_numpy(gt["actions"]).float().to(device)[None]  # (1, K-1, 4)
    target = gt["start"][11:13]
    state = gt["states"][-1].copy()
    first_success = None
    stage = furthest_stage(gt["states"])  # the real context frames count too
    for t in range(K - 1, horizon):
        a = torch.from_numpy(pol(state)).float().to(device)[None, None]
        acts_full = torch.cat([acts, a], 1)[:, -K:]
        z_next = wm.dynamics(z[:, -K:], acts_full)
        z = torch.cat([z, z_next[:, None]], 1)[:, -K:]
        acts = acts_full[:, 1:]
        pose = wm.read_pose(z_next)[0].cpu().numpy()
        q = pose[7:11] / max(np.linalg.norm(pose[7:11]), 1e-6)
        prev, state = state, np.concatenate([pose[:7], q, target]).astype(np.float32)
        stage = max(stage, stage_of(state))
        if imagined_success(state, prev):
            first_success = t + 1
            break
    return {"progress": progress(state, gt["start"]), "success": first_success is not None,
            "first_success": first_success, "final_state": state, "stage": stage}


def stage_confusion(rows: list[dict]) -> dict:
    """Furthest-stage confusion table over all episodes: ``matrix[i][j]`` counts episodes whose furthest stage
    was ``STAGES[i]`` in physics and ``STAGES[j]`` in imagination. Also per policy, and the share on the
    diagonal (both sides failed, or succeeded, at the same stage)."""

    def table(pairs: list[tuple[int, int]]) -> dict:
        m = np.zeros((len(STAGES), len(STAGES)), dtype=int)
        for g, w in pairs:
            m[g, w] += 1
        n = int(m.sum())
        return {"matrix": m.tolist(), "n": n, "agreement": float(np.trace(m) / n) if n else None,
                "imagined_further": int(np.triu(m, 1).sum()), "imagined_shorter": int(np.tril(m, -1).sum())}

    per = {r["policy"]: table(list(zip(r["gt_stage_per_seed"], r["wm_stage_per_seed"]))) for r in rows}
    every = [p for r in rows for p in zip(r["gt_stage_per_seed"], r["wm_stage_per_seed"])]
    return {"stages": list(STAGES), "rows": "physics", "columns": "imagination",
            "definition": "furthest stage reached, from the 13-number state (modo_sim.env.pick_place.stage_of)",
            "all": table(every), "per_policy": per}


def provenance(world_model: str) -> dict:
    """Code version, commit, command and the checkpoint's SHA-256, as in benchmarks/fidelity.py."""
    import hashlib
    import sys

    from modo_sim.bench.fidelity import _git_commit

    try:
        from importlib.metadata import version

        modo_version = version("modo-sim")
    except Exception:
        modo_version = "unknown"
    try:
        h = hashlib.sha256(Path(world_model).read_bytes()).hexdigest()
    except OSError:
        h = None
    return {"modo_version": modo_version, "git_commit": _git_commit(), "command": " ".join(sys.argv),
            "world_model_sha256": h,
            "metrics_version": "v0.8.1: Spearman and Kendall tie-aware; MMRV tie rule as in fidelity.mmrv()"}


def bootstrap(G: np.ndarray, W: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    """95% intervals over start states, resampled jointly for all policies (paired design)."""
    rng = np.random.default_rng(seed)
    out: dict[str, list[float]] = {"spearman": [], "mmrv": [], "mean_abs_gap": []}
    for _ in range(n_boot):
        idx = rng.integers(0, G.shape[1], G.shape[1])
        g, w = G[:, idx].mean(1), W[:, idx].mean(1)
        out["spearman"].append(spearman(g, w))
        out["mmrv"].append(mmrv(g, w))
        out["mean_abs_gap"].append(float(np.abs(g - w).mean()))
    ci = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in out.items()}
    return ci | {"n_dropped": {k: int(np.sum(np.isnan(v))) for k, v in out.items()}}


def imagined_only(rows: list[dict]) -> dict:
    """Scores over the start states the world model actually had to imagine.

    A start solved inside the context window counts as a shared success in the main score; that outcome was
    observed, not predicted. This drops such starts (per policy) and recomputes success and progress
    metrics, plus the share of starts solved in context. Works on rows from any ``pick_place_v1`` result.
    """
    def per_policy(r: dict, key: str) -> tuple[float, float, int]:
        """Mean true and imagined ``key`` over the starts not solved in context, and how many were kept."""
        keep = [not c for c in r.get("success_in_context_per_seed", [False] * len(r[f"gt_{key}_per_seed"]))]
        g = [v for v, k in zip(r[f"gt_{key}_per_seed"], keep) if k]
        w = [v for v, k in zip(r[f"wm_{key}_per_seed"], keep) if k]
        return (float(np.mean(g)) if g else float("nan"), float(np.mean(w)) if w else float("nan"), len(g))

    out: dict[str, Any] = {"in_context_fraction": {r["policy"]: float(np.mean(r.get("success_in_context_per_seed", [0])))
                                   for r in rows}}
    for key in ("success", "progress"):
        pairs = [per_policy(r, key) for r in rows]
        g = np.array([p[0] for p in pairs])
        w = np.array([p[1] for p in pairs])
        ok = ~(np.isnan(g) | np.isnan(w))
        out[key] = {"spearman": spearman(g[ok], w[ok]), "kendall_tau_b": kendall_tau_b(g[ok], w[ok]),
                    "pairwise_agreement": pairwise_agreement(g[ok], w[ok]), "mmrv": mmrv(g[ok], w[ok]),
                    "mean_abs_gap": float(np.abs(g[ok] - w[ok]).mean()) if ok.any() else float("nan"),
                    "starts_used": {r["policy"]: p[2] for r, p in zip(rows, pairs)}}
    return out


def run(world_model: str, seeds: int = 30, horizon: int = 100, first_seed: int = FIRST_SEED,
        device: str = "cpu", policies: list[str] | None = None, log: Callable[[str], None] = print,
        split: str | None = None) -> dict:
    """Score a pick-and-place world model checkpoint under ``pick_place_v1`` and return the result.

    Every policy in the benchmark pool (or the names in ``policies``) runs from start states
    ``first_seed`` .. ``first_seed + seeds - 1`` for at most ``horizon`` steps, in physics and in the world
    model. Returns ``{"summary": ..., "policies": [...]}``; success rates and progress are in [0, 1],
    ``final_cube_err_cm`` in centimetres.
    """
    from modo_sim.bench.splits import check_seed_range

    split_used = check_seed_range(first_seed, seeds, split)   # refuses unlogged locked test start states
    api = world_model == "oracle" or (":" in world_model and not Path(world_model).exists())
    wm: Any
    if api:
        wm = load_pick_place_model(world_model)
        context = wm.context
    else:
        wm = ModoWorldModel.load(world_model, device)
        if wm.cfg.task != "pick_place":
            raise ValueError(f"{world_model} was trained for task {wm.cfg.task!r}, not pick_place.")
        context = wm.cfg.context
    env = ModoPickPlaceEnv(obs_mode="rgb_state", width=128, height=128)
    pool = benchmark_policies()
    names = policies or list(pool)
    rows, t0 = [], time.perf_counter()
    for name in names:
        gp, wp, gs, ws, cube_err, g_first, w_first, in_context = [], [], [], [], [], [], [], []
        g_stage, w_stage = [], []
        for s in range(first_seed, first_seed + seeds):
            gt = ground_truth(pool[name], s, horizon, context, env)
            im = success_in_context(gt, context) or (
                imagined_api(pool[name], s, gt, wm, horizon) if api else imagined(pool[name], s, gt, wm, horizon, device))
            in_context.append(bool(im.get("in_context")))
            gp.append(gt["progress"])
            wp.append(im["progress"])
            gs.append(float(gt["success"]))
            ws.append(float(im["success"]))
            g_stage.append(int(gt["stage"]))
            w_stage.append(int(im["stage"]))
            g_first.append(gt["first_success"])
            w_first.append(im["first_success"])
            cube_err.append(float(np.linalg.norm(gt["final_state"][4:7] - im["final_state"][4:7]) * 100))
        rows.append({"policy": name, "gt_success": float(np.mean(gs)), "wm_success": float(np.mean(ws)),
                     "gt_progress": float(np.mean(gp)), "wm_progress": float(np.mean(wp)),
                     "final_cube_err_cm": float(np.mean(cube_err)),
                     "gt_success_per_seed": gs, "wm_success_per_seed": ws,
                     "gt_first_success_step_per_seed": g_first, "wm_first_success_step_per_seed": w_first,
                     "gt_progress_per_seed": gp, "wm_progress_per_seed": wp,
                     "success_in_context_per_seed": in_context,
                     "gt_stage_per_seed": g_stage, "wm_stage_per_seed": w_stage})
        log(f"{name:15s} success true {np.mean(gs):.2f} imagined {np.mean(ws):.2f}   "
            f"progress true {np.mean(gp):.3f} imagined {np.mean(wp):.3f}  ({time.perf_counter() - t0:.0f} s)")
    env.close()

    def scores(key: str) -> dict:
        """Ranking metrics and bootstrap intervals for ``success`` or ``progress``."""
        g = np.array([r[f"gt_{key}"] for r in rows])
        w = np.array([r[f"wm_{key}"] for r in rows])
        G = np.array([r[f"gt_{key}_per_seed"] for r in rows])
        W = np.array([r[f"wm_{key}_per_seed"] for r in rows])
        return {"spearman": spearman(g, w), "kendall_tau_b": kendall_tau_b(g, w),
                "pairwise_agreement": pairwise_agreement(g, w), "mmrv": mmrv(g, w),
                "mean_abs_gap": float(np.abs(g - w).mean()), "ci95": bootstrap(G, W)}

    succ, prog = scores("success"), scores("progress")
    summary = {"world_model": world_model, "env_id": "ModoPickPlace-v1", "protocol": PROTOCOL,
               "termination": "stop at first success in physics and in imagination",
               "n_policies": len(rows), "seeds": seeds, "first_seed": first_seed, "horizon": horizon,
               "context": context, "primary_score": "success",
               "success": succ, "progress": prog,
               # top-level copies of the primary score, for tools that read summary["spearman"]
               "spearman": succ["spearman"], "mmrv": succ["mmrv"], "mean_abs_gap": succ["mean_abs_gap"],
               "ci95": succ["ci95"], "seconds": time.perf_counter() - t0}
    summary["imagined_only"] = imagined_only(rows)
    summary["stage_confusion"] = stage_confusion(rows)
    from modo_sim.bench.verdicts import verdicts_from_rows

    summary["verdicts"] = verdicts_from_rows(rows, "gt_success_per_seed", "wm_success_per_seed")
    summary.update(provenance(world_model))
    summary["split"] = split_used
    return {"summary": summary, "policies": rows}


def main() -> None:
    """Command line: ``python -m modo_sim.bench.pick_place_fidelity --world-model wm.pt --out result.json``."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--world-model", required=True,
                   help="a Modo pick-and-place wm.pt, 'oracle', or package.module:Class (PickPlaceWorldModelAPI)")
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--horizon", type=int, default=100)
    p.add_argument("--first-seed", type=int, default=FIRST_SEED)
    p.add_argument("--policies", nargs="*", default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=Path("fidelity_pick_place.json"))
    a = p.parse_args()
    res = run(a.world_model, a.seeds, a.horizon, a.first_seed, a.device, a.policies)
    a.out.write_text(json.dumps(res, indent=1))
    s = res["summary"]
    for key in ("success", "progress"):
        m = s[key]
        print(f"{key:8s} Spearman {m['spearman']:.3f}  Kendall {m['kendall_tau_b']:.3f}  MMRV {m['mmrv']:.4f}  "
              f"mean gap {m['mean_abs_gap']:.3f}")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()

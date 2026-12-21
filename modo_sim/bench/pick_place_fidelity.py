# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Fidelity Benchmark on ModoPickPlace-v0: does a world model rank pick-and-place policies like physics?

For each policy in the pool (``modo_sim.env.pick_place.benchmark_policies``) and each start state:

* **ground truth**: run the policy in MuJoCo for ``horizon`` steps and score the final ``progress``;
* **imagination**: give the world model the first ``context`` real frames (produced by the same policy),
  then run the same policy closed-loop inside it. The policy sees the state read out of the imagined latents
  by the world model's probe (hand, finger opening, cube pose) plus the platform position, which never moves.

Both are scored with the same ``progress`` function, so the world model is judged exactly (Spearman, MMRV,
mean gap, bootstrap intervals over start states).

    python -m modo_sim.bench.pick_place_fidelity --world-model wm.pt --seeds 30 --out fid_pick_place.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from modo_sim.bench.fidelity import mmrv, spearman
from modo_sim.env.pick_place import ModoPickPlaceEnv, benchmark_policies, progress
from modo_sim.neural.world_model import ModoWorldModel, preprocess_frames, to_tensor

FIRST_SEED = 100_000  # start states the training data never used (data seeds start at 0)


def _new_policy(make, seed):
    pol = make(seed)
    if hasattr(pol, "reset"):
        pol.reset()
    return pol


def ground_truth(make, seed: int, horizon: int, context: int, env: ModoPickPlaceEnv) -> dict:
    obs, info = env.reset(seed=seed)
    pol = _new_policy(make, seed)
    start = obs["state"].copy()
    frames, states, actions = [obs["rgb"]], [obs["state"]], []
    for t in range(horizon):
        a = pol(obs["state"])
        obs, _, _, _, info = env.step(a)
        actions.append(a)
        if t < context - 1:
            frames.append(obs["rgb"])
            states.append(obs["state"])
    return {"start": start, "frames": np.stack(frames[:context]), "states": np.stack(states[:context]),
            "actions": np.stack(actions[: context - 1]), "progress": info["progress"],
            "success": info["is_success"], "final_state": obs["state"]}


@torch.no_grad()
def imagined(make, seed: int, gt: dict, wm: ModoWorldModel, horizon: int, device: str) -> dict:
    K = wm.cfg.context
    pol = _new_policy(make, seed)
    for s in gt["states"][:-1]:          # replay the context steps so stateful policies are in step
        pol(s)
    z = wm.encoder(to_tensor(torch.from_numpy(preprocess_frames(gt["frames"], wm.cfg.image_size))).to(device))[None]
    acts = torch.from_numpy(gt["actions"]).float().to(device)[None]  # (1, K-1, 4)
    target = gt["start"][11:13]
    state = gt["states"][-1].copy()
    for _ in range(horizon - (K - 1)):
        a = torch.from_numpy(pol(state)).float().to(device)[None, None]
        acts_full = torch.cat([acts, a], 1)[:, -K:]
        z_next = wm.dynamics(z[:, -K:], acts_full)
        z = torch.cat([z, z_next[:, None]], 1)[:, -K:]
        acts = acts_full[:, 1:]
        pose = wm.read_pose(z_next)[0].cpu().numpy()
        q = pose[7:11] / max(np.linalg.norm(pose[7:11]), 1e-6)
        state = np.concatenate([pose[:7], q, target]).astype(np.float32)
    return {"progress": progress(state, gt["start"]), "final_state": state}


def bootstrap(G: np.ndarray, W: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    out = {"spearman": [], "mmrv": [], "mean_abs_gap": []}
    for _ in range(n_boot):
        idx = rng.integers(0, G.shape[1], G.shape[1])
        g, w = G[:, idx].mean(1), W[:, idx].mean(1)
        out["spearman"].append(spearman(g, w))
        out["mmrv"].append(mmrv(g, w))
        out["mean_abs_gap"].append(float(np.abs(g - w).mean()))
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in out.items()}


def run(world_model: str, seeds: int = 30, horizon: int = 100, first_seed: int = FIRST_SEED,
        device: str = "cpu", policies: list[str] | None = None, log=print) -> dict:
    wm = ModoWorldModel.load(world_model, device)
    if wm.cfg.task != "pick_place":
        raise ValueError(f"{world_model} was trained for task {wm.cfg.task!r}, not pick_place.")
    env = ModoPickPlaceEnv(obs_mode="rgb_state", width=128, height=128)
    pool = benchmark_policies()
    names = policies or list(pool)
    rows, t0 = [], time.perf_counter()
    for name in names:
        gp, wp, cube_err = [], [], []
        for s in range(first_seed, first_seed + seeds):
            gt = ground_truth(pool[name], s, horizon, wm.cfg.context, env)
            im = imagined(pool[name], s, gt, wm, horizon, device)
            gp.append(gt["progress"])
            wp.append(im["progress"])
            cube_err.append(float(np.linalg.norm(gt["final_state"][4:7] - im["final_state"][4:7]) * 100))
        rows.append({"policy": name, "gt_progress": float(np.mean(gp)), "wm_progress": float(np.mean(wp)),
                     "final_cube_err_cm": float(np.mean(cube_err)),
                     "gt_progress_per_seed": gp, "wm_progress_per_seed": wp})
        log(f"{name:15s} true {np.mean(gp):.3f}  imagined {np.mean(wp):.3f}  ({time.perf_counter() - t0:.0f} s)")
    env.close()
    g = np.array([r["gt_progress"] for r in rows])
    w = np.array([r["wm_progress"] for r in rows])
    G = np.array([r["gt_progress_per_seed"] for r in rows])
    W = np.array([r["wm_progress_per_seed"] for r in rows])
    summary = {"world_model": world_model, "env_id": "ModoPickPlace-v0", "n_policies": len(rows), "seeds": seeds,
               "first_seed": first_seed, "horizon": horizon, "context": wm.cfg.context,
               "spearman": spearman(g, w), "mmrv": mmrv(g, w), "mean_abs_gap": float(np.abs(g - w).mean()),
               "ci95": bootstrap(G, W), "seconds": time.perf_counter() - t0}
    return {"summary": summary, "policies": rows}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--world-model", required=True)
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
    print(f"Spearman {s['spearman']:.3f}  MMRV {s['mmrv']:.4f}  mean gap {s['mean_abs_gap']:.3f}  -> {a.out}")


if __name__ == "__main__":
    main()

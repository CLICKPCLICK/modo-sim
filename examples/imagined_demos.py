# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Collect expert demonstrations *inside a learned world model* (Phase 2 gate, step 1).

The question of Phase 2 is whether a policy trained inside the world model works in
MuJoCo. This script builds the training data for that test without any MuJoCo states
after the start:

* MuJoCo renders the first ``context`` frames of an episode (the pusher holds still);
* from then on every step happens in the world model. The scripted expert observes
  only the state the world model's probe reads out of its latents, plans its push
  (on its own scratch MuJoCo copy synced to that imagined state, exactly as in the
  Fidelity Benchmark) and its delta action is fed to the world model;
* the episode ends when the *imagined* T-block covers the target (coverage >= 0.95)
  or after ``--max-steps``.

Each episode is saved in the same format as ``training/generate_dataset.py`` (``state``,
``action`` (delta), ``success``), so ``training/train_diffusion.py --data <out>``
trains a Diffusion Policy on imagined states only. ``success`` is the imagined
success. As a diagnostic (never used for training) the same delta actions are also
replayed open-loop in MuJoCo from the same start, and the real outcome is stored as
``replay_success`` / ``replay_final_coverage``.

Usage:
    python examples/imagined_demos.py --world-model kit/world_model/wm.pt \
        --seeds 0 500 --workers 4 --out data/imagined_expert_kit
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import get_context
from pathlib import Path
import sys
import time

import gymnasium as gym
import numpy as np
import torch

import modo_sim  # noqa: F401
from modo_sim.data import episode_path
from modo_sim.neural.world_model import pose_to_state
from modo_sim.physics.mujoco_backend import MujocoBackend

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from fidelity import ExpertPolicy, to_delta  # noqa: E402
from world_model_api import load_world_model  # noqa: E402

_G: dict = {}


def _init(wm_path: str, env_id: str) -> None:
    torch.set_num_threads(1)
    from modo_sim.env import scene_path

    _G["wm"] = load_world_model(wm_path, "cpu", env_id)
    _G["expert"] = ExpertPolicy(0.0, scene_path(env_id))
    _G["backend"] = MujocoBackend(xml_path=scene_path(env_id))
    _G["env_id"] = env_id


@torch.no_grad()
def imagine_episode(seed: int, max_steps: int, out_dir: str) -> dict:
    wm, expert, backend, env_id = _G["wm"], _G["expert"], _G["backend"], _G["env_id"]
    K = wm.context
    env = gym.make(env_id, obs_mode="rgb_state", action_mode="delta").unwrapped
    obs, _ = env.reset(seed=seed)
    frames, states = [obs["rgb"]], [obs["state"]]
    ctx_actions = []
    for _ in range(K - 1):  # real context: the pusher holds still
        a0 = np.zeros(2, np.float32)
        obs, *_ = env.step(a0)
        frames.append(obs["rgb"])
        states.append(obs["state"])
        ctx_actions.append(a0)
    env.close()

    poses = list(wm.reset(np.array(frames), np.array(ctx_actions, np.float32).reshape(K - 1, 2)))
    hist = [np.asarray(s, np.float32) for s in states]
    expert.reset(seed)
    deltas, cov, success = list(ctx_actions), 0.0, False
    for _ in range(max_steps):
        pos_a = expert(hist)
        d = to_delta(pos_a, poses[-1][:2], backend)
        p = np.asarray(wm.step(d), np.float32)
        poses.append(p)
        hist.append(pose_to_state(np.stack(poses[-2:]), backend.dt * 10)[-1].astype(np.float32))
        deltas.append(d)
        cov = float(backend.coverage_from_pose(p[2:4], float(np.arctan2(p[5], p[4])))[0])
        if cov >= 0.95:
            success = True
            break

    # Diagnostic only: the same commands, open loop, in real physics.
    renv = gym.make(env_id, obs_mode="state", action_mode="delta").unwrapped
    renv.reset(seed=seed)
    rinfo = {"coverage": 0.0, "is_success": False}
    for d in deltas:
        _, _, _, _, rinfo = renv.step(np.asarray(d, np.float32))
    renv.close()

    ep = {"state": np.stack(hist).astype(np.float32), "action": np.stack(deltas).astype(np.float32),
          "success": np.asarray(success), "imagined_final_coverage": np.asarray(cov, np.float32),
          "replay_success": np.asarray(bool(rinfo["is_success"])),
          "replay_final_coverage": np.asarray(float(rinfo["coverage"]), np.float32),
          "seed": np.asarray(seed, np.int64)}
    path = episode_path(out_dir, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **ep)
    return {"seed": seed, "steps": len(deltas), "success": success, "imagined_final_coverage": cov,
            "replay_success": bool(rinfo["is_success"]), "replay_final_coverage": float(rinfo["coverage"])}


def _run(args_tuple):
    return imagine_episode(*args_tuple)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--world-model", required=True)
    p.add_argument("--env-id", default="ModoPushT-v0")
    p.add_argument("--seeds", type=int, nargs=2, default=[0, 500], metavar=("FIRST", "STOP"))
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    seeds = list(range(*args.seeds))
    jobs = [(s, args.max_steps, str(args.out)) for s in seeds]
    t0, rows = time.perf_counter(), []
    ctx = get_context("spawn")
    with ctx.Pool(args.workers, initializer=_init, initargs=(args.world_model, args.env_id)) as pool:
        for i, r in enumerate(pool.imap_unordered(_run, jobs), 1):
            rows.append(r)
            if i % 25 == 0 or i == len(jobs):
                ok = np.mean([x["success"] for x in rows])
                rok = np.mean([x["replay_success"] for x in rows])
                print(f"  {i}/{len(jobs)} episodes  imagined success {ok:.2f}  replay success {rok:.2f}  "
                      f"({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)
    rows.sort(key=lambda r: r["seed"])
    summary = {"world_model": args.world_model, "env_id": args.env_id, "seeds": args.seeds,
               "max_steps": args.max_steps, "n": len(rows),
               "imagined_success_rate": float(np.mean([r["success"] for r in rows])),
               "replay_success_rate": float(np.mean([r["replay_success"] for r in rows])),
               "replay_success_given_imagined_success": float(np.mean(
                   [r["replay_success"] for r in rows if r["success"]] or [np.nan])),
               "mean_steps": float(np.mean([r["steps"] for r in rows])),
               "minutes": (time.perf_counter() - t0) / 60, "episodes": rows}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metadata.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "episodes"}, indent=1))


if __name__ == "__main__":
    main()

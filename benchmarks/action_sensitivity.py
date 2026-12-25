# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""How strongly does a world model react to the action it is given?

A world model trained mostly on one kind of behaviour can learn to predict that behaviour and ignore the
action. This script measures it directly. Policies are run in MuJoCo; at sampled moments where the block is
being pushed, the world model is started from the true context (frames, actions, and states for privileged
models) and rolled ``--steps`` steps forward three times: with the recorded actions, with the actions rotated
by 90 degrees, and with zero actions. The *effect* of a perturbation is how far the predicted block ends up
from where it ends up with the recorded actions (block position in metres, plus the yaw difference times
``--yaw-scale`` metres per radian). The physics oracle does the same, so

    sensitivity = mean effect in the world model / mean effect in physics      (per policy family)

is 1.0 for the oracle by construction, below 1 for a model that under-reacts to actions and above 1 for one
that over-reacts.

    python benchmarks/action_sensitivity.py --world-model kit --seeds 5 --out sensitivity.json
    python benchmarks/action_sensitivity.py --world-model oracle --seeds 2          # check: sensitivity 1.0
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from modo_sim.bench.fidelity import make_policy, run_ground_truth
from modo_sim.bench.world_model_api import WorldModelAPI, load_world_model
from modo_sim.physics.mujoco_backend import MujocoBackend

ROT90 = np.array([[0.0, -1.0], [1.0, 0.0]])


def block_pose(p: np.ndarray) -> np.ndarray:
    """(x, y, yaw) of the block from a 6-number pose (pusher x, y, block x, y, cos yaw, sin yaw)."""
    return np.array([p[2], p[3], np.arctan2(p[5], p[4])])


def pose_distance(a: np.ndarray, b: np.ndarray, yaw_scale: float) -> float:
    """Block position difference (m) plus yaw difference (rad) times ``yaw_scale`` (m/rad)."""
    dyaw = np.arctan2(np.sin(a[2] - b[2]), np.cos(a[2] - b[2]))
    return float(np.hypot(a[0] - b[0], a[1] - b[1]) + yaw_scale * abs(dyaw))


def rollout(wm: WorldModelAPI, frames: np.ndarray, states: np.ndarray, deltas: np.ndarray, t: int,
            actions: np.ndarray) -> np.ndarray:
    """Start ``wm`` from the true context ending at step ``t`` and apply ``actions``; return the final block pose."""
    k = wm.context
    states_ctx = states[t - k + 1:t + 1] if wm.privileged else None
    pose = wm.reset(frames[t - k + 1:t + 1], deltas[t - k + 1:t], states_ctx)[-1]
    for a in actions:
        pose = wm.step(np.asarray(a, np.float32))
    return block_pose(pose)


def moments(states: np.ndarray, context: int, steps: int, per_episode: int, min_move: float,
            rng: np.random.Generator) -> list[int]:
    """Steps where the block moves at least ``min_move`` metres in physics over the next ``steps`` steps."""
    T = len(states) - 1
    cand = [t for t in range(context - 1, T - steps)
            if np.hypot(*(states[t + steps, 4:6] - states[t, 4:6])) >= min_move]
    if len(cand) > per_episode:
        cand = sorted(rng.choice(cand, per_episode, replace=False).tolist())
    return cand


def family(name: str) -> str:
    """Policy family of a policy name: dp, planner, random."""
    return "dp" if name.startswith("dp_") else "planner" if name.startswith("expert") else name


def main() -> None:
    """Command line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--world-model", required=True, help="'kit' (the reference model), a wm.pt path, or 'oracle'")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--first-seed", type=int, default=200_000)
    p.add_argument("--horizon", type=int, default=150)
    p.add_argument("--steps", type=int, default=5, help="steps each perturbed action sequence is applied")
    p.add_argument("--per-episode", type=int, default=8, help="moments sampled per episode")
    p.add_argument("--min-move", type=float, default=0.002, help="block motion (m) that makes a moment count")
    p.add_argument("--yaw-scale", type=float, default=0.05, help="metres per radian of yaw in the effect")
    p.add_argument("--expert-eps", type=float, nargs="*", default=[0.0, 0.5])
    p.add_argument("--dp-steps", type=int, nargs="*", default=[20000, 90000],
                   help="Fidelity Kit Diffusion Policy checkpoints (training steps)")
    p.add_argument("--out", type=Path, default=Path("action_sensitivity.json"))
    a = p.parse_args()

    from modo_sim.cli import KIT_REPO
    from huggingface_hub import hf_hub_download

    def kit(path: str) -> str:
        return hf_hub_download(KIT_REPO, path)

    wm_spec = kit("world_model/wm.pt") if a.world_model == "kit" else a.world_model
    wm = load_world_model(wm_spec)
    oracle = load_world_model("oracle")
    context = max(wm.context, oracle.context)
    specs = [("dp", kit(f"policies/dp_pusht_state_step{s}.pt")) for s in a.dp_steps]
    specs += [("expert", e) for e in a.expert_eps] + [("random",)]

    backend = MujocoBackend()
    rng = np.random.default_rng(0)
    rows, t0 = [], time.time()
    for spec in specs:
        pol = make_policy(spec)
        for seed in range(a.first_seed, a.first_seed + a.seeds):
            pol.reset(seed)
            states, frames, _, deltas, _ = run_ground_truth(pol, seed, a.horizon, context, backend=backend)
            for t in moments(states, context, a.steps, a.per_episode, a.min_move, rng):
                rec = deltas[t:t + a.steps]
                perturbations = {"rotate90": rec @ ROT90.T, "zero": np.zeros_like(rec)}
                row = {"policy": pol.name, "family": family(pol.name), "seed": seed, "t": t}
                for who, model in (("wm", wm), ("oracle", oracle)):
                    base = rollout(model, frames, states, deltas, t, rec)
                    for k, acts in perturbations.items():
                        row[f"{who}_{k}"] = pose_distance(rollout(model, frames, states, deltas, t, acts), base,
                                                          a.yaw_scale)
                rows.append(row)
        print(f"{pol.name:24s} {sum(r['policy'] == pol.name for r in rows):4d} moments  "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)

    def summarise(sel: list[dict]) -> dict:
        out = {"moments": len(sel)}
        for k in ("rotate90", "zero"):
            w = np.array([r[f"wm_{k}"] for r in sel])
            o = np.array([r[f"oracle_{k}"] for r in sel])
            out[k] = {"wm_effect_mean_m": float(w.mean()), "oracle_effect_mean_m": float(o.mean()),
                      "sensitivity": float(w.mean() / o.mean()) if o.mean() > 0 else None}
        return out

    fams = sorted({r["family"] for r in rows})
    result = {
        "world_model": a.world_model,
        "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
        "definition": "effect = distance between the final block pose with perturbed and with recorded actions "
                      "(position in m + yaw_scale * |yaw difference|); sensitivity = mean world-model effect / "
                      "mean physics-oracle effect over the same moments",
        "all": summarise(rows),
        "per_family": {f: summarise([r for r in rows if r["family"] == f]) for f in fams},
        "moments": rows,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"{'family':10s} {'moments':>7s} {'rotate90':>9s} {'zero':>7s}   (sensitivity = world model / physics)")
    for f in [*fams, "all"]:
        s = result["per_family"].get(f, result["all"])
        print(f"{f:10s} {s['moments']:7d} {s['rotate90']['sensitivity']:9.2f} {s['zero']['sensitivity']:7.2f}")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()

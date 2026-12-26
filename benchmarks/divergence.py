# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Time to divergence: at which step does an imagined episode leave the physics episode?

Final coverage hides when an imagined rollout goes wrong: a model that loses the block at step 10 and one that loses
it at step 140 can end with the same error. For each policy and start state this script runs the episode in MuJoCo
and closed-loop in the world model under Fidelity Protocol 1.0 (matched delta actions, the policy continues from
its physics context), with the benchmark's own functions (``run_ground_truth``, ``run_imagined``), and compares the
two step by step:

* the block position error (cm), the block yaw error (degrees) and the pusher position error (cm) at every step;
* the **time to divergence**: the first imagined step whose block error exceeds ``--threshold`` (default 2 cm),
  counted from the hand-over; an episode that never exceeds it is censored at the horizon.

The summary gives per policy and per policy family (``dp``, ``expert``, ``bc``, ...) the median time to divergence
(``null`` when fewer than half the episodes diverge, with the share that did), and the mean error curve. Per-step
arrays are written only with ``--save-steps`` (compressed ``.npz`` next to the JSON). Scores are not computed or
changed: this is an analysis next to the benchmark, not part of it.

    python benchmarks/divergence.py --world-model kit --expert-eps 0 0.5 --seeds 2 --out divergence.json
    python benchmarks/plot_divergence.py divergence.json --out divergence.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import modo_sim  # noqa: E402,F401  # registers the tasks
from modo_sim.bench.policies import make_policy  # noqa: E402
from modo_sim.bench.protocol import episode_target, run_ground_truth, run_imagined  # noqa: E402
from modo_sim.bench.splits import DEV_FIRST_SEED  # noqa: E402
from modo_sim.bench.world_model_api import load_world_model  # noqa: E402
from modo_sim.physics.mujoco_backend import MujocoBackend  # noqa: E402

THRESHOLD_CM = 2.0


def step_errors(imagined: np.ndarray, states: np.ndarray) -> dict[str, np.ndarray]:
    """Per-step errors between imagined poses (T, 6) and physics states (T, 11): block cm, yaw deg, pusher cm."""
    n = min(len(imagined), len(states))
    im, st = np.asarray(imagined[:n], np.float64), np.asarray(states[:n], np.float64)
    block = np.linalg.norm(im[:, 2:4] - st[:, 4:6], axis=1) * 100
    pusher = np.linalg.norm(im[:, :2] - st[:, :2], axis=1) * 100
    d = np.arctan2(im[:, 5], im[:, 4]) - np.arctan2(st[:, 7], st[:, 6])
    yaw = np.degrees(np.abs(np.arctan2(np.sin(d), np.cos(d))))
    return {"block_cm": block, "yaw_deg": yaw, "pusher_cm": pusher}


def time_to_divergence(block_cm: np.ndarray, start: int, threshold: float = THRESHOLD_CM) -> int | None:
    """Steps after the hand-over (index ``start``) until the block error first exceeds ``threshold``; None if never."""
    over = np.flatnonzero(np.asarray(block_cm[start:]) > threshold)
    return int(over[0]) if over.size else None


def family(name: str) -> str:
    """Policy family from its name: ``dp_pusht_state_step10000`` -> ``dp``, ``expert_eps0.5`` -> ``expert``."""
    return re.split(r"[_\d]", name, maxsplit=1)[0] or name


def summarise(episodes: list[dict], horizon_steps: int) -> dict:
    """Median time to divergence (None if under half the episodes diverge), share diverged, mean error curve."""
    ttd = [e["time_to_divergence"] for e in episodes]
    diverged = [t for t in ttd if t is not None]
    share = len(diverged) / len(ttd) if ttd else 0.0
    # the median exists only if at least half the episodes diverged (the others are censored beyond the horizon)
    median = float(np.median([t if t is not None else np.inf for t in ttd])) if share >= 0.5 else None
    curves = np.array([e["block_cm"] for e in episodes], float) if episodes else np.zeros((0, 0))
    return {"episodes": len(episodes), "share_diverged": share, "median_time_to_divergence": median,
            "censored_at": horizon_steps,
            "mean_block_error_cm": curves.mean(0).round(4).tolist() if len(curves) else [],
            "final_block_error_cm": float(curves[:, -1].mean()) if len(curves) else None}


def run(world_model: str, specs: list[tuple], seeds: int = 30, first_seed: int = DEV_FIRST_SEED, horizon: int = 150,
        threshold: float = THRESHOLD_CM, env_id: str = "ModoPushT-v0", log=print) -> tuple[dict, dict]:
    """Returns (result JSON, per-step arrays keyed ``<policy>__s<seed>__<error>``)."""
    wm = load_world_model(world_model, env_id=env_id)
    backend = MujocoBackend()
    K = int(wm.context)
    episodes: dict[str, list[dict]] = {}
    arrays: dict[str, np.ndarray] = {}
    for spec in specs:
        pol = make_policy(spec)
        for seed in range(first_seed, first_seed + seeds):
            t0 = time.perf_counter()
            target = episode_target(env_id, seed)
            states, frames, pos, deltas, _ = run_ground_truth(pol, seed, horizon, K, True, backend, env_id, n_frames=K)
            poses, _ = run_imagined(pol, wm, states, frames, pos, seed, horizon, backend, gt_deltas=deltas,
                                    in_step=True, target=target)
            err = step_errors(poses, states)
            ttd = time_to_divergence(err["block_cm"], K - 1, threshold)
            episodes.setdefault(pol.name, []).append({
                "seed": seed, "time_to_divergence": ttd, "block_cm": err["block_cm"][K - 1:].round(4).tolist(),
                "final_block_cm": float(err["block_cm"][-1]), "max_yaw_deg": float(err["yaw_deg"][K - 1:].max())})
            for k, v in err.items():
                arrays[f"{pol.name}__s{seed}__{k}"] = v.astype(np.float32)
            log(f"{pol.name:24s} seed {seed}: time to divergence {ttd if ttd is not None else '>' + str(horizon - K + 1)}"
                f"  final block error {err['block_cm'][-1]:.2f} cm  ({time.perf_counter() - t0:.0f} s)")
    steps = horizon - K + 1
    fams: dict[str, list[dict]] = {}
    for name, eps in episodes.items():
        fams.setdefault(family(name), []).extend(eps)
    result = {
        "description": "Per-step block error between closed-loop imagined and physics episodes (Protocol 1.0), and "
                       "the time to divergence: steps after the hand-over until the block error exceeds the threshold.",
        "world_model": world_model, "world_model_name": getattr(wm, "name", None), "env_id": env_id,
        "protocol": "1.0", "context": K, "horizon": horizon, "threshold_cm": threshold, "seeds": seeds,
        "first_seed": first_seed,
        "policies": {n: {"summary": summarise(e, steps), "episodes": [{k: x[k] for k in ("seed", "time_to_divergence",
                     "final_block_cm", "max_yaw_deg")} for x in e]} for n, e in episodes.items()},
        "families": {f: summarise(e, steps) for f, e in fams.items()},
        "all": summarise([e for v in episodes.values() for e in v], steps),
    }
    return result, arrays


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--world-model", required=True, help="kit, oracle, oracle-true-velocity, a wm.pt or module:Class")
    p.add_argument("--policies", nargs="*", default=[], help="Diffusion Policy checkpoints")
    p.add_argument("--bc-policies", nargs="*", default=[])
    p.add_argument("--expert-eps", type=float, nargs="*", default=[])
    p.add_argument("--references", action="store_true", help="also run random and hold")
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--first-seed", type=int, default=DEV_FIRST_SEED)
    p.add_argument("--horizon", type=int, default=150)
    p.add_argument("--threshold", type=float, default=THRESHOLD_CM, help="block error (cm) that counts as diverged")
    p.add_argument("--env-id", default="ModoPushT-v0")
    p.add_argument("--save-steps", action="store_true", help="also write per-step errors to <out>.npz (compressed)")
    p.add_argument("--kit-dir", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    wm = a.world_model
    if wm == "kit":
        from modo_sim.cli import download_kit

        wm = str(download_kit("quick", True, a.kit_dir) / "world_model" / "wm.pt")
    specs = ([("dp", x) for x in a.policies] + [("bc", x) for x in a.bc_policies]
             + [("expert", e) for e in a.expert_eps] + ([("random",), ("hold",)] if a.references else []))
    if not specs:
        p.error("give at least one policy (--policies, --bc-policies, --expert-eps or --references)")
    res, arrays = run(wm, specs, a.seeds, a.first_seed, a.horizon, a.threshold, a.env_id)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    if a.save_steps:
        np.savez_compressed(a.out.with_suffix(".npz"), **arrays)
    for f, s in res["families"].items():
        m = s["median_time_to_divergence"]
        print(f"{f:10s} median time to divergence {('>' + str(s['censored_at'])) if m is None else f'{m:.0f}'} steps"
              f"  diverged {s['share_diverged']:.2f}  final block error {s['final_block_error_cm']:.2f} cm")
    print(f"-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

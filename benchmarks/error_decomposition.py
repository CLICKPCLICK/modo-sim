# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Error decomposition: where does a world model's error enter? Perception, one-step dynamics, compounding, closed loop.

For the same (policy, start state) episodes the script runs the physics episode once (rendering every frame) and
measures the world model in four stages, each adding one source of error to the previous one:

(a) **perception**: ``reset`` on the true context frames; the poses it reports for those frames against the true
    poses (a privileged model gets the true states and scores 0 here).
(b) **one-step**: teacher forcing. At every ``--one-step-every``-th step ``t`` after the hand-over, ``reset`` on the true
    frames and actions up to ``t`` and ``step`` once with the action physics executed; the predicted pose against the
    true pose at ``t + 1``.
(c) **open loop**: from the context, the model replays the delta actions physics executed (no policy feedback); the
    final pose against the true final pose.
(d) **closed loop**: the benchmark's own Protocol 1.0 rollout, where the policy acts on the model's poses.

Each stage is scored in the units that matter for the benchmark: the block position error (cm) and the coverage error
``|coverage(predicted pose) - coverage(true pose)|``. Stage (d) uses final coverages, as the benchmark does.

**Attribution.** With stage coverage errors ``P``, ``O``, ``L``, ``C`` for (a)-(d), the closed-loop error ``C`` is split
into ``perception = P``, ``one-step = max(O - P, 0)``, ``compounding = max(L - max(O, P), 0)`` (error that grows when
predictions feed on predictions under fixed actions) and ``closed-loop feedback = C - (the three above)`` (the policy
reacting to the model's poses; can be negative when feedback corrects errors). Shares are these parts over ``C``. The
stages are nested, not independent, so the split is a guide to where to look first, not an exact accounting.

    python benchmarks/error_decomposition.py --world-model kit --expert-eps 0 0.5 --seeds 5 --out decomposition.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import modo_sim  # noqa: E402,F401  # registers the tasks
from modo_sim.bench.policies import make_policy  # noqa: E402
from modo_sim.bench.protocol import coverage_of, episode_target, run_ground_truth, run_imagined  # noqa: E402
from modo_sim.bench.splits import DEV_FIRST_SEED  # noqa: E402
from modo_sim.bench.world_model_api import load_world_model  # noqa: E402
from modo_sim.physics.mujoco_backend import MujocoBackend  # noqa: E402

STAGES = ("perception", "one_step", "open_loop", "closed_loop")


def _block_cm(pose, state) -> float:
    return float(np.linalg.norm(np.asarray(pose, float)[2:4] - np.asarray(state, float)[4:6]) * 100)


def _cov(backend, pose, target) -> float:
    p = np.asarray(pose, float)
    return coverage_of(backend, p[2:4], float(np.arctan2(p[5], p[4])), target)


def _cov_state(backend, s, target) -> float:
    s = np.asarray(s, float)
    return coverage_of(backend, s[4:6], float(np.arctan2(s[7], s[6])), target)


def attribute(p: float, o: float, l_: float, c: float) -> dict:
    """Split the closed-loop coverage error ``c`` over the stages (see the module docstring)."""
    parts = {"perception": p, "one_step": max(o - p, 0.0), "compounding": max(l_ - max(o, p), 0.0)}
    parts["closed_loop_feedback"] = c - sum(parts.values())
    shares = {k: (v / c if c > 1e-12 else None) for k, v in parts.items()}
    return {"parts": parts, "shares": shares}


def episode(wm, policy, seed: int, horizon: int, every: int, backend, env_id: str) -> dict:
    K = int(wm.context)
    target = episode_target(env_id, seed)
    states, frames, pos, deltas, _ = run_ground_truth(policy, seed, horizon, K, True, backend, env_id)
    priv = bool(getattr(wm, "privileged", False))
    # (a) perception
    read = np.asarray(wm.reset(frames[:K], np.asarray(deltas[:K - 1], np.float32).reshape(-1, 2),
                               states[:K] if priv else None))
    a_block = float(np.mean([_block_cm(read[i], states[i]) for i in range(K)]))
    a_cov = float(np.mean([abs(_cov(backend, read[i], target) - _cov_state(backend, states[i], target)) for i in range(K)]))
    # (b) one-step, teacher forced
    b_block, b_cov = [], []
    for t in range(K - 1, horizon, every):
        lo = t - K + 1
        wm.reset(frames[lo:t + 1], np.asarray(deltas[lo:t], np.float32).reshape(-1, 2), states[lo:t + 1] if priv else None)
        p = np.asarray(wm.step(np.asarray(deltas[t], np.float32)))
        b_block.append(_block_cm(p, states[t + 1]))
        b_cov.append(abs(_cov(backend, p, target) - _cov_state(backend, states[t + 1], target)))
    # (c) open loop under the recorded actions, (d) closed loop
    true_final = _cov_state(backend, states[horizon], target)
    ol, _ = run_imagined(policy, wm, states, frames, pos, seed, horizon, backend, replay=True, gt_deltas=deltas,
                         target=target)
    cl, _ = run_imagined(policy, wm, states, frames, pos, seed, horizon, backend, gt_deltas=deltas, in_step=True,
                         target=target)
    return {"seed": seed,
            "perception": {"block_cm": a_block, "coverage_error": a_cov},
            "one_step": {"block_cm": float(np.mean(b_block)), "coverage_error": float(np.mean(b_cov)), "steps": len(b_block)},
            "open_loop": {"block_cm": _block_cm(ol[-1], states[horizon]),
                          "coverage_error": abs(_cov(backend, ol[-1], target) - true_final)},
            "closed_loop": {"block_cm": _block_cm(cl[-1], states[horizon]),
                            "coverage_error": abs(_cov(backend, cl[-1], target) - true_final)}}


def summarise(eps: list[dict]) -> dict:
    out = {s: {k: float(np.mean([e[s][k] for e in eps])) for k in ("block_cm", "coverage_error")} for s in STAGES}
    out["attribution"] = attribute(*(out[s]["coverage_error"] for s in STAGES))
    out["episodes"] = len(eps)
    return out


def run(world_model: str, specs: list[tuple], seeds: int = 5, first_seed: int = DEV_FIRST_SEED, horizon: int = 150,
        every: int = 5, env_id: str = "ModoPushT-v0", log=print) -> dict:
    wm = load_world_model(world_model, env_id=env_id)
    backend = MujocoBackend()
    per_policy = {}
    for spec in specs:
        pol = make_policy(spec)
        eps = []
        for seed in range(first_seed, first_seed + seeds):
            t0 = time.perf_counter()
            backend.reset(seed=seed)
            eps.append(episode(wm, pol, seed, horizon, every, backend, env_id))
            e = eps[-1]
            log(f"{pol.name:20s} seed {seed}: coverage error  perception {e['perception']['coverage_error']:.3f}  "
                f"one-step {e['one_step']['coverage_error']:.3f}  open loop {e['open_loop']['coverage_error']:.3f}  "
                f"closed loop {e['closed_loop']['coverage_error']:.3f}  ({time.perf_counter() - t0:.0f} s)")
        per_policy[pol.name] = {"summary": summarise(eps), "episodes": eps}
    every_ep = [e for p in per_policy.values() for e in p["episodes"]]
    return {"description": "Error of a world model at four nested stages (perception, one-step teacher-forced, open "
                           "loop under recorded actions, closed loop), and an attribution of the closed-loop coverage "
                           "error to them (benchmarks/error_decomposition.py).",
            "world_model": world_model, "world_model_name": getattr(wm, "name", None), "env_id": env_id,
            "protocol": "1.0", "seeds": seeds, "first_seed": first_seed, "horizon": horizon,
            "one_step_every": every, "context": int(wm.context),
            "policies": per_policy, "all": summarise(every_ep)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--world-model", required=True, help="kit, oracle-true-velocity, a wm.pt or module:Class")
    ap.add_argument("--policies", nargs="*", default=[], help="Diffusion Policy checkpoints")
    ap.add_argument("--expert-eps", type=float, nargs="*", default=[])
    ap.add_argument("--references", action="store_true", help="also random and hold")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--first-seed", type=int, default=DEV_FIRST_SEED)
    ap.add_argument("--horizon", type=int, default=150)
    ap.add_argument("--one-step-every", type=int, default=5, help="teacher-forced step every N steps")
    ap.add_argument("--env-id", default="ModoPushT-v0")
    ap.add_argument("--kit-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    wm = a.world_model
    if wm == "kit":
        from modo_sim.cli import download_kit

        wm = str(download_kit("quick", True, a.kit_dir) / "world_model" / "wm.pt")
    specs = ([("dp", x) for x in a.policies] + [("expert", e) for e in a.expert_eps]
             + ([("random",), ("hold",)] if a.references else []))
    if not specs:
        ap.error("give at least one policy (--policies, --expert-eps or --references)")
    res = run(wm, specs, a.seeds, a.first_seed, a.horizon, a.one_step_every, a.env_id)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    s = res["all"]
    print("stage         block error (cm)   coverage error")
    for st in STAGES:
        print(f"{st:13s} {s[st]['block_cm']:12.2f} {s[st]['coverage_error']:16.3f}")
    print("share of the closed-loop coverage error: " + ", ".join(
        f"{k} {'n/a' if v is None else f'{v:.0%}'}" for k, v in s["attribution"]["shares"].items()))
    print(f"-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

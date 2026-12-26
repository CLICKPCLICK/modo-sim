# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Counterfactual action ranking: does a world model order alternative action sequences from one state like physics?

The Fidelity Benchmark asks whether a model ranks *policies*. A planner needs a different skill: ranking candidate
*action sequences* from the same state (counterfactual action fidelity, Yu et al. 2026). From each start state the
model gets its usual Protocol 1.0 context (the first real frames and actions; context states only for privileged
models). Then ``K`` candidate sequences of ``horizon`` delta actions are built:

* the scripted planner's own sequence from that state (candidate 0);
* ``K - 1`` copies of it with Gaussian noise of growing size (standard deviation from ``--noise-min`` to
  ``--noise-max``), clipped to [-1, 1], so candidates span good to poor.

Each candidate is executed in MuJoCo (after the same context actions) and inside the model, and scored by its final
coverage. Per start state the script reports the Spearman correlation between true and imagined coverage over the
candidates, the top-1 hit (does the model's best candidate have the best true coverage, within 0.01) and the regret
of picking the model's best (true coverage lost). The summary averages them over start states; a start state whose
true scores are all equal has no ranking and is left out of the Spearman mean. The model's ``reset_batch`` /
``step_batch`` run all candidates at once when present.

Each start state is saved to ``<out>/states/s<seed>.json`` as it finishes and reused on a rerun.

    python benchmarks/counterfactual_ranking.py --world-model kit --seeds 20 --out runs/cf_kit
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import gymnasium as gym
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import modo_sim  # noqa: E402,F401  # registers the tasks
from modo_sim.bench.metrics import spearman  # noqa: E402
from modo_sim.bench.policies import ExpertPolicy, make_policy, to_delta  # noqa: E402
from modo_sim.bench.protocol import coverage_of, run_ground_truth  # noqa: E402
from modo_sim.bench.splits import DEV_FIRST_SEED  # noqa: E402
from modo_sim.bench.world_model_api import load_world_model  # noqa: E402
from modo_sim.physics.mujoco_backend import MujocoBackend  # noqa: E402

DEFAULTS = {"candidates": 16, "horizon": 60, "noise_min": 0.05, "noise_max": 1.0}
TIE = 0.01


def context(seed: int, k: int, env_id: str) -> dict:
    """The model's context at a start state: first ``k`` real frames, the ``k - 1`` actions between, states."""
    states, frames, _, deltas, _ = run_ground_truth(make_policy(("hold",)), seed, k - 1, k, True, env_id=env_id,
                                                    n_frames=k)
    return {"frames": np.asarray(frames[:k], np.uint8), "actions": np.asarray(deltas[:k - 1], np.float32).reshape(-1, 2),
            "states": np.asarray(states[:k], np.float32)}


def _env(env_id: str):
    return gym.make(env_id, obs_mode="state", action_mode="delta").unwrapped


def planner_sequence(seed: int, ctx: dict, horizon: int, env_id: str) -> np.ndarray:
    """The scripted planner's delta actions for ``horizon`` steps after the context, executed in MuJoCo."""
    from modo_sim.env import scene_path

    env, pol = _env(env_id), ExpertPolicy(0.0, scene_path(env_id))
    try:
        obs, _ = env.reset(seed=seed)
        pol.reset(seed)
        hist = [obs["state"]]
        for a in ctx["actions"]:
            obs, *_ = env.step(a)
            hist.append(obs["state"])
        out = []
        for _ in range(horizon):
            d = to_delta(pol(hist), hist[-1][:2], env.backend)
            obs, *_ = env.step(d)
            hist.append(obs["state"])
            out.append(d)
        return np.asarray(out, np.float32)
    finally:
        env.close()


def candidates(base: np.ndarray, k: int, noise_min: float, noise_max: float, seed: int) -> tuple[np.ndarray, list]:
    """``k`` sequences: ``base`` and ``k - 1`` noisy copies (growing noise). Returns (k, T, 2) and the noise levels."""
    rng = np.random.default_rng([seed, 243])
    sig = list(np.linspace(noise_min, noise_max, k - 1)) if k > 1 else []
    seqs = [base] + [np.clip(base + s * rng.standard_normal(base.shape), -1, 1) for s in sig]
    return np.asarray(seqs, np.float32), [0.0] + [float(s) for s in sig]


def true_coverages(seed: int, ctx: dict, seqs: np.ndarray, env_id: str) -> np.ndarray:
    out = []
    for seq in seqs:
        env = _env(env_id)
        try:
            _, info = env.reset(seed=seed)
            for a in np.concatenate([ctx["actions"], seq]):
                _, _, _, _, info = env.step(np.asarray(a, np.float32))
            out.append(float(info["coverage"]))
        finally:
            env.close()
    return np.asarray(out)


def imagined_poses(wm, ctx: dict, seqs: np.ndarray) -> np.ndarray:
    """Final imagined poses (K, 6), with the batch API when the model has one, else one candidate at a time."""
    n = len(seqs)
    states = ctx["states"] if getattr(wm, "privileged", False) else None
    if callable(getattr(wm, "reset_batch", None)) and callable(getattr(wm, "step_batch", None)):
        poses = np.asarray(wm.reset_batch(np.repeat(ctx["frames"][None], n, 0), np.repeat(ctx["actions"][None], n, 0),
                                          None if states is None else np.repeat(states[None], n, 0)))[:, -1]
        for t in range(seqs.shape[1]):
            poses = np.asarray(wm.step_batch(np.ascontiguousarray(seqs[:, t])))
        return poses
    out = []
    for seq in seqs:
        p = np.asarray(wm.reset(ctx["frames"], ctx["actions"], states))[-1]
        for a in seq:
            p = np.asarray(wm.step(a))
        out.append(p)
    return np.asarray(out)


def score_state(true: np.ndarray, imagined: np.ndarray) -> dict:
    """Spearman over candidates, top-1 hit and regret of trusting the model's pick."""
    rho = spearman(true, imagined)
    pick = int(np.argmax(imagined))
    return {"spearman": None if np.isnan(rho) else float(rho),
            "top1": bool(true[pick] >= true.max() - TIE), "regret": float(true.max() - true[pick])}


def run(world_model: str, out: str | Path, seeds: int = 20, first_seed: int = DEV_FIRST_SEED,
        env_id: str = "ModoPushT-v0", log=print, **overrides) -> dict:
    cfg = {**DEFAULTS, **overrides}
    out = Path(out)
    (out / "states").mkdir(parents=True, exist_ok=True)
    wm = load_world_model(world_model, env_id=env_id)
    backend = MujocoBackend()
    k = int(wm.context)
    rows = []
    for seed in range(first_seed, first_seed + seeds):
        path = out / "states" / f"s{seed}.json"
        if path.exists():
            rows.append(json.loads(path.read_text()))
            continue
        t0 = time.perf_counter()
        ctx = context(seed, k, env_id)
        base = planner_sequence(seed, ctx, cfg["horizon"], env_id)
        seqs, noise = candidates(base, cfg["candidates"], cfg["noise_min"], cfg["noise_max"], seed)
        true = true_coverages(seed, ctx, seqs, env_id)
        backend.reset(seed=seed)
        im = np.array([coverage_of(backend, p[2:4], float(np.arctan2(p[5], p[4]))) for p in imagined_poses(wm, ctx, seqs)])
        row = {"seed": seed, **score_state(true, im), "true_coverage": true.round(6).tolist(),
               "imagined_coverage": im.round(6).tolist(), "noise": noise, "seconds": time.perf_counter() - t0}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(row))
        tmp.replace(path)
        rows.append(row)
        rho = "n/a" if row["spearman"] is None else f"{row['spearman']:.3f}"
        log(f"seed {seed}: Spearman {rho}  top-1 {row['top1']}  regret {row['regret']:.3f}  ({row['seconds']:.0f} s)")
    rhos = [r["spearman"] for r in rows if r["spearman"] is not None]
    p = Path(world_model)
    result = {"description": "Spearman between true and imagined final coverage over candidate action sequences from "
                             "each start state (planner sequence plus graded noise), averaged over start states.",
              "world_model": world_model, "world_model_name": getattr(wm, "name", None),
              "world_model_sha256": hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None,
              "env_id": env_id, "seeds": seeds, "first_seed": first_seed, "context": k,
              "candidates": cfg["candidates"], "horizon": cfg["horizon"], "noise_min": cfg["noise_min"],
              "noise_max": cfg["noise_max"], "batched": bool(callable(getattr(wm, "step_batch", None))),
              "summary": {"mean_spearman": float(np.mean(rhos)) if rhos else None,
                          "median_spearman": float(np.median(rhos)) if rhos else None,
                          "states_with_ranking": len(rhos), "top1_rate": float(np.mean([r["top1"] for r in rows])),
                          "mean_regret": float(np.mean([r["regret"] for r in rows]))},
              "states": [{x: r[x] for x in ("seed", "spearman", "top1", "regret")} for r in rows]}
    (out / "counterfactual_ranking.json").write_text(json.dumps(result, indent=1))
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--world-model", required=True, help="kit, oracle, a wm.pt or package.module:Class")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--first-seed", type=int, default=DEV_FIRST_SEED)
    ap.add_argument("--candidates", type=int, default=DEFAULTS["candidates"], help="K sequences per start state")
    ap.add_argument("--horizon", type=int, default=DEFAULTS["horizon"], help="actions per sequence")
    ap.add_argument("--noise-min", type=float, default=DEFAULTS["noise_min"])
    ap.add_argument("--noise-max", type=float, default=DEFAULTS["noise_max"])
    ap.add_argument("--env-id", default="ModoPushT-v0")
    ap.add_argument("--kit-dir", type=Path, default=None)
    a = ap.parse_args(argv)
    wm = a.world_model
    if wm == "kit":
        from modo_sim.cli import download_kit

        wm = str(download_kit("quick", True, a.kit_dir) / "world_model" / "wm.pt")
    res = run(wm, a.out, a.seeds, a.first_seed, a.env_id, candidates=a.candidates, horizon=a.horizon,
              noise_min=a.noise_min, noise_max=a.noise_max)
    s = res["summary"]
    m = "n/a" if s["mean_spearman"] is None else f"{s['mean_spearman']:.3f}"
    print(f"mean Spearman over candidates {m} ({s['states_with_ranking']} start states with a ranking)  "
          f"top-1 rate {s['top1_rate']:.2f}  mean regret {s['mean_regret']:.3f}")
    print(f"-> {a.out / 'counterfactual_ranking.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

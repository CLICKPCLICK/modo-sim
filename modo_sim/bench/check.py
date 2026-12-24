# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Check a world model against the Fidelity Benchmark API in seconds, before a long scoring run.

    python benchmarks/check_world_model.py --world-model my_package.my_module:MyModel
    python benchmarks/check_world_model.py --world-model runs/world_model/wm.pt --env-id ModoPushL-v0

It builds the model with the same loader as ``fidelity.py`` and, on a few real episodes:

1. checks ``name``, ``context`` and ``privileged``;
2. calls ``reset`` with ``context`` real 128 x 128 frames and checks the shape ``(context, 6)``,
   finite values and that ``(cos, sin)`` of the yaw has unit length;
3. calls ``step`` with delta actions in ``[-1, 1]^2`` and checks shape ``(6,)`` and finite values;
4. compares the poses read from the context frames with the true poses, in cm and degrees
   (a unit, axis or sign mistake shows up as a large error);
5. times ``step`` and estimates how long one Fidelity track would take.

Exit code 0 when every hard check passes, 1 otherwise. Large read-out errors are warnings,
because a model may legitimately read poses less precisely.
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from modo_sim.bench.fidelity import RandomPolicy, run_ground_truth
from modo_sim.bench.world_model_api import POSE_IDX, load_world_model

WARN_POS_CM, WARN_YAW_DEG = 2.0, 10.0


def check(spec: str, env_id: str = "ModoPushT-v0", episodes: int = 3, steps: int = 30, track_policies: int = 10,
          track_seeds: int = 30, horizon: int = 150) -> dict:
    """Run every check and return a report; ``report['ok']`` is False if a hard check failed."""
    rep: dict = {"world_model": spec, "env_id": env_id, "errors": [], "warnings": []}

    def fail(msg: str) -> None:
        """Record a hard failure."""
        rep["errors"].append(msg)

    wm = load_world_model(spec, env_id=env_id)
    K = getattr(wm, "context", None)
    if not isinstance(getattr(wm, "name", None), str) or not wm.name:
        fail("`name` must be a non-empty string")
    if not isinstance(K, (int, np.integer)) or K < 1:
        fail(f"`context` must be a positive int, got {K!r}")
        rep["ok"] = False
        return rep
    if not isinstance(getattr(wm, "privileged", False), (bool, np.bool_)):
        fail("`privileged` must be a bool")
    rep.update(name=wm.name, context=int(K), privileged=bool(wm.privileged))

    pos_err, yaw_err, step_times = [], [], []
    rng = np.random.default_rng(0)
    for ep in range(episodes):
        seed = 300_000 + ep
        states, frames, _, deltas, _ = run_ground_truth(RandomPolicy(), seed, K + steps, K, True, env_id=env_id)
        if frames.shape[1:] != (128, 128, 3) or frames.dtype != np.uint8:
            fail(f"unexpected benchmark frames {frames.shape} {frames.dtype}")
        a_ctx = np.asarray(deltas[:K - 1], np.float32).reshape(K - 1, 2)
        read = np.asarray(wm.reset(frames[:K], a_ctx, states[:K] if wm.privileged else None))
        if read.shape != (K, 6):
            fail(f"reset() returned shape {read.shape}, expected ({K}, 6)")
            break
        if not np.all(np.isfinite(read)):
            fail("reset() returned non-finite values")
            break
        norm = np.linalg.norm(read[:, 4:6], axis=1)
        if np.any(np.abs(norm - 1) > 0.15):
            fail(f"reset(): (cos, sin) of the yaw should have unit length, got norms {np.round(norm, 3).tolist()}")
        true = states[:K][:, POSE_IDX]
        pos_err.append(np.linalg.norm(read[:, 2:4] - true[:, 2:4], axis=1).mean() * 100)
        yaw_err.append(np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(read[:, 5], read[:, 4]) - np.arctan2(true[:, 5], true[:, 4])))))).mean())
        for t in range(steps):
            a = deltas[K - 1 + t] if t % 2 == 0 else rng.uniform(-1, 1, 2).astype(np.float32)
            t0 = time.perf_counter()
            p = np.asarray(wm.step(np.asarray(a, np.float32)))
            step_times.append(time.perf_counter() - t0)
            if p.shape != (6,):
                fail(f"step() returned shape {p.shape}, expected (6,)")
                break
            if not np.all(np.isfinite(p)):
                fail(f"step() returned non-finite values at step {t}")
                break
        if rep["errors"]:
            break

    if pos_err:
        rep["readout_t_pos_err_cm"] = round(float(np.mean(pos_err)), 3)
        rep["readout_t_yaw_err_deg"] = round(float(np.mean(yaw_err)), 3)
        if rep["readout_t_pos_err_cm"] > WARN_POS_CM:
            rep["warnings"].append(f"T position read from the context frames is {rep['readout_t_pos_err_cm']:.1f} cm off: "
                                   "check units (metres) and axes")
        if rep["readout_t_yaw_err_deg"] > WARN_YAW_DEG:
            rep["warnings"].append(f"T yaw read from the context frames is {rep['readout_t_yaw_err_deg']:.1f} deg off: "
                                   "check the yaw sign and the (cos, sin) order")
    if step_times:
        ms = float(np.median(step_times)) * 1000
        rep["step_ms"] = round(ms, 3)
        # Fidelity runs each policy twice in the world model (closed loop and replay) per seed.
        rep["estimated_track_minutes_wm_only"] = round(ms / 1000 * horizon * 2 * track_seeds * track_policies / 60, 1)
    rep["ok"] = not rep["errors"]
    return rep


def main() -> None:
    """Command line: ``python -m modo_sim.bench.check --world-model package.module:Class``."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--world-model", required=True, help="wm.pt checkpoint, 'oracle', 'frozen' or package.module:Class")
    p.add_argument("--env-id", default="ModoPushT-v0")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--steps", type=int, default=30)
    args = p.parse_args()
    rep = check(args.world_model, args.env_id, args.episodes, args.steps)
    print(f"world model : {rep.get('name')}  (context {rep.get('context')}, privileged {rep.get('privileged')})")
    if "readout_t_pos_err_cm" in rep:
        print(f"read-out    : T position {rep['readout_t_pos_err_cm']:.2f} cm, yaw {rep['readout_t_yaw_err_deg']:.2f} deg "
              "(context frames vs true state)")
    if "step_ms" in rep:
        print(f"speed       : {rep['step_ms']:.2f} ms per step; about {rep['estimated_track_minutes_wm_only']:.0f} min "
              "of world-model time for a 10-policy, 30-seed track (physics time not included)")
    for w in rep["warnings"]:
        print("WARNING     :", w)
    for e in rep["errors"]:
        print("ERROR       :", e)
    print("PASS" if rep["ok"] else "FAIL")
    sys.exit(0 if rep["ok"] else 1)


if __name__ == "__main__":
    main()

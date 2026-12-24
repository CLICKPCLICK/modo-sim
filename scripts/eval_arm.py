# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""ModoArmPushT-v0 report: expert success through the inverse kinematics, tip tracking error and speed.

    python scripts/eval_arm.py --first-seed 200000 --seeds 50 --out arm_report.json

* Expert: ``ArmPushTExpert`` (the Push-T scripted expert planning on a synced Push-T copy) drives the arm for at
  most 300 steps per start state.
* Tip tracking error: distance between the commanded tip target and the measured tip after every step.
* Speed: headless steps per second with random actions, for ModoArmPushT-v0 and ModoPushT-v0 on this machine.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np

import modo_sim  # noqa: F401
from modo_sim.env.arm_push_t import ArmPushTExpert


def speed(env_id: str, steps: int = 2000) -> float:
    """Headless steps per second with uniform random actions."""
    env = gym.make(env_id, obs_mode="state")
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    t0 = time.perf_counter()
    for _ in range(steps):
        _, _, term, trunc, _ = env.step(rng.uniform(-1, 1, 2).astype(np.float32))
        if term or trunc:
            env.reset()
    env.close()
    return steps / (time.perf_counter() - t0)


def main() -> None:
    """Command line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--first-seed", type=int, default=200_000)
    p.add_argument("--seeds", type=int, default=50)
    p.add_argument("--out", type=Path, default=Path("arm_report.json"))
    a = p.parse_args()

    env = gym.make("ModoArmPushT-v0", obs_mode="state")
    episodes, all_err = [], []
    t0 = time.time()
    for s in range(a.first_seed, a.first_seed + a.seeds):
        obs, info = env.reset(seed=s)
        ex = ArmPushTExpert(env)
        ex.reset()
        errs = []
        for t in range(300):
            obs, _, term, trunc, info = env.step(ex(obs))
            errs.append(info["tip_error_m"])
            if term or trunc:
                break
        all_err += errs
        episodes.append({"seed": s, "success": bool(info["is_success"]), "steps": t + 1,
                         "final_coverage": float(info["coverage"]), "tip_error_mean_m": float(np.mean(errs)),
                         "tip_error_max_m": float(np.max(errs))})
        print(f"seed {s}: success {episodes[-1]['success']}  coverage {info['coverage']:.3f}  "
              f"tip error mean {100 * np.mean(errs):.2f} cm  max {100 * np.max(errs):.2f} cm", flush=True)
    env.close()
    e = np.array(all_err)
    report = {
        "env_id": "ModoArmPushT-v0", "first_seed": a.first_seed, "seeds": a.seeds, "horizon": 300,
        "expert_success_rate": float(np.mean([x["success"] for x in episodes])),
        "mean_final_coverage": float(np.mean([x["final_coverage"] for x in episodes])),
        "tip_error_m": {"mean": float(e.mean()), "median": float(np.median(e)), "p95": float(np.percentile(e, 95)),
                        "max": float(e.max()), "steps": int(e.size)},
        "steps_per_second": {"ModoArmPushT-v0": speed("ModoArmPushT-v0"), "ModoPushT-v0": speed("ModoPushT-v0")},
        "seconds": time.time() - t0, "episodes": episodes,
    }
    a.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "episodes"}, indent=1))


if __name__ == "__main__":
    main()

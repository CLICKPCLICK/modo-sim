# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Success of the scripted expert on a push task over consecutive start states.

    python scripts/eval_expert.py ModoPushTContact-v0 200000 50 out.json   # env id, first seed, seeds, output

Each episode runs at most 300 steps; the output lists every episode and the success rate.
"""

import json
import sys
import time

import gymnasium as gym
import numpy as np

import modo_sim  # noqa: F401
from modo_sim.experts import PushTExpert

env_id, first, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
env = gym.make(env_id, obs_mode="state")
b = env.unwrapped.backend
rows = []
t0 = time.time()
for s in range(first, first + n):
    obs, _ = env.reset(seed=s)
    ex = PushTExpert(b)
    for t in range(300):
        obs, _, term, trunc, info = env.step(ex(obs))
        if term or trunc:
            break
    rows.append({"seed": s, "success": bool(info["is_success"]), "steps": t + 1, "final_coverage": float(info["coverage"])})
out = {"env_id": env_id, "first_seed": first, "seeds": n, "horizon": 300,
       "success_rate": float(np.mean([r["success"] for r in rows])),
       "mean_final_coverage": float(np.mean([r["final_coverage"] for r in rows])),
       "median_steps_when_solved": float(np.median([r["steps"] for r in rows if r["success"]] or [float("nan")])),
       "seconds": time.time() - t0, "episodes": rows}
print(json.dumps({k: v for k, v in out.items() if k != "episodes"}))
if len(sys.argv) > 4:
    with open(sys.argv[4], "w") as fh:
        fh.write(json.dumps(out, indent=1) + "\n")

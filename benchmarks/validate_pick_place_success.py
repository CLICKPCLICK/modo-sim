# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""How well does the imagined success rule match the physics success rule on ModoPickPlace-v1?

The pick-and-place benchmark (protocol ``pick_place_v1``) judges success inside a world model with
``imagined_success(state, prev)``: the environment's rule rewritten for states alone (cube still between
two steps instead of the simulator's cube velocity). This script applies both rules to every step of
true rollouts from all eight benchmark policies and reports:

* per-step agreement, false positives and false negatives (states, not episodes);
* the same counted only near the thresholds (cube speed within 0.02-0.08 m/s, finger opening 2.6-3.6 cm);
* per-episode agreement on whether and when the first success happens.

    python benchmarks/validate_pick_place_success.py --seeds 100 --out results/pick_place/success_rule_validation.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

import modo_sim.env  # noqa: F401
from modo_sim.bench.pick_place_fidelity import imagined_success
from modo_sim.env.pick_place import benchmark_policies


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seeds", type=int, default=100)
    p.add_argument("--first-seed", type=int, default=300_000)
    p.add_argument("--horizon", type=int, default=100)
    p.add_argument("--out", type=Path, default=Path("success_rule_validation.json"))
    a = p.parse_args()
    env = gym.make("ModoPickPlace-v1").unwrapped
    pool = benchmark_policies()
    per_policy, tot = {}, np.zeros(4, int)  # tp, fp, fn, tn over all states
    near = np.zeros(4, int)
    ep_agree = ep_total = 0
    lags = []
    for name, make in pool.items():
        c = np.zeros(4, int)
        agree = 0
        for s in range(a.first_seed, a.first_seed + a.seeds):
            obs, _ = env.reset(seed=s)
            pol = make(s)
            prev = obs["state"]
            first_env = first_rule = None
            for t in range(a.horizon):
                obs, _, _, _, info = env.step(pol(obs["state"]))  # keeps stepping: every state is a test case
                st = obs["state"]
                e, r = bool(info["is_success"]), imagined_success(st, prev)
                k = 0 if e and r else 1 if r else 2 if e else 3
                c[k] += 1
                speed = float(np.linalg.norm(env.data.qvel[env._cube_v:env._cube_v + 3]))
                if 0.02 <= speed <= 0.08 or 0.026 <= st[3] <= 0.036:
                    near[k] += 1
                if first_env is None and e:
                    first_env = t
                if first_rule is None and r:
                    first_rule = t
                prev = st
            agree += (first_env is None) == (first_rule is None)
            if first_env is not None and first_rule is not None:
                lags.append(first_rule - first_env)
        tot += c
        ep_agree += agree
        ep_total += a.seeds
        per_policy[name] = {"states": int(c.sum()), "agree": float((c[0] + c[3]) / c.sum()),
                            "false_positive": int(c[1]), "false_negative": int(c[2]),
                            "episodes_same_outcome": f"{agree}/{a.seeds}"}
        print(f"{name:15s} state agreement {per_policy[name]['agree']:.4f}  FP {c[1]:4d}  FN {c[2]:4d}  "
              f"episodes {agree}/{a.seeds}")
    lags = np.array(lags) if lags else np.zeros(1)
    res = {"env_id": "ModoPickPlace-v1", "rule": "modo_sim.bench.pick_place_fidelity.imagined_success",
           "seeds": a.seeds, "first_seed": a.first_seed, "horizon": a.horizon,
           "states": {"total": int(tot.sum()), "agreement": float((tot[0] + tot[3]) / tot.sum()),
                      "true_positive": int(tot[0]), "false_positive": int(tot[1]),
                      "false_negative": int(tot[2]), "true_negative": int(tot[3])},
           "near_threshold_states": {"total": int(near.sum()),
                                     "agreement": float((near[0] + near[3]) / max(near.sum(), 1)),
                                     "false_positive": int(near[1]), "false_negative": int(near[2])},
           "episodes": {"same_outcome": ep_agree, "total": ep_total,
                        "first_success_lag_steps": {"median": float(np.median(lags)),
                                                    "min": int(lags.min()), "max": int(lags.max())}},
           "per_policy": per_policy}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("states", "near_threshold_states", "episodes")}, indent=1))


if __name__ == "__main__":
    main()

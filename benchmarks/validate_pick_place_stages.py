# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Check the state-only failure-stage labels against MuJoCo's own view of each episode.

``modo_sim.env.pick_place.stage_of`` labels a stage from the 13-number state, so that physics and imagined
episodes get the same rule. Physics also knows the contacts. For each episode this script records the first
step at which the state rule says *grasp*, *place* and *release*, and the first step at which MuJoCo reports
both fingers touching the cube (``info["grasped"]``), the cube resting on the platform (``info["placed"]``)
and success (``info["is_success"]``), and prints each episode's stage timeline for a hand check.

    python benchmarks/validate_pick_place_stages.py --episodes 10 --out stage_check.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


from modo_sim.env.pick_place import STAGES, ModoPickPlaceEnv, PickPlaceExpert, RandomPlay, stage_of


def first(flags: list[bool]) -> int | None:
    return next((i for i, f in enumerate(flags) if f), None)


def episode(env: ModoPickPlaceEnv, policy, seed: int, horizon: int) -> dict:
    obs, info = env.reset(seed=seed)
    policy.reset()
    st, grasped, placed, success = [stage_of(obs["state"])], [info["grasped"]], [info["placed"]], [info["is_success"]]
    for _ in range(horizon):
        obs, _, terminated, _, info = env.step(policy(obs["state"]))
        st.append(stage_of(obs["state"]))
        grasped.append(info["grasped"])
        placed.append(info["placed"])
        success.append(info["is_success"])
        if terminated:
            break
    changes = [(0, STAGES[st[0]])] + [(t, STAGES[s]) for t, s in enumerate(st) if t and s != st[t - 1]]
    return {"seed": seed, "steps": len(st) - 1, "furthest_stage": STAGES[max(st)], "success": bool(success[-1]),
            "state_grasp_step": first([s >= 2 and s <= 4 for s in st]), "contact_grasp_step": first(grasped),
            "state_place_step": first([s >= 5 for s in st]), "env_placed_step": first(placed),
            "state_release_step": first([s == 6 for s in st]), "env_success_step": first(success),
            "timeline": changes}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--first-seed", type=int, default=200_000)
    p.add_argument("--horizon", type=int, default=200)
    p.add_argument("--out", type=Path, default=Path("pick_place_stage_check.json"))
    a = p.parse_args()
    env = ModoPickPlaceEnv(obs_mode="state")
    out = {}
    for name, pol in (("expert_eps0", PickPlaceExpert(0.0, seed=0)), ("expert_eps0.5", PickPlaceExpert(0.5, seed=0)),
                      ("random_play", RandomPlay(seed=0))):
        rows = [episode(env, pol, s, a.horizon) for s in range(a.first_seed, a.first_seed + a.episodes)]
        out[name] = rows
        print(f"\n{name}")
        for r in rows:
            print(f"  seed {r['seed']}: furthest {r['furthest_stage']:8s} success {r['success']!s:5s}  "
                  f"grasp state/contact {r['state_grasp_step']}/{r['contact_grasp_step']}  "
                  f"place state/env {r['state_place_step']}/{r['env_placed_step']}  "
                  f"release state/success {r['state_release_step']}/{r['env_success_step']}")
            print("     timeline:", ", ".join(f"{t}:{s}" for t, s in r["timeline"]))
        counts = {s: sum(r["furthest_stage"] == s for r in rows) for s in STAGES}
        print("  furthest stages:", {k: v for k, v in counts.items() if v})
    env.close()
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()

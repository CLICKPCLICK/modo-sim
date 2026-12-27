# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Physical plausibility of a world model's closed-loop imagined rollouts (issue #251).

For each policy and start state this runs the benchmark's own closed-loop imagined rollout (Protocol 1.0 hand-over,
``run_imagined`` with matched context) and counts, per imagined step, pusher-block penetration, impossible jumps and
block motion without contact (``modo_sim/bench/plausibility.py``). The physics oracle gives (near) zero rates.

    python benchmarks/plausibility.py --world-model kit --expert-eps 0 0.5 --references --seeds 30 --out p.json

The result is a separate JSON (an opt-in summary block per policy and for all policies); it is not used in verdicts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import modo_sim  # noqa: E402,F401  # registers the tasks
from modo_sim.bench.plausibility import Shapes, Thresholds, plausibility, plausibility_lines  # noqa: E402
from modo_sim.bench.policies import make_policy  # noqa: E402
from modo_sim.bench.protocol import episode_target, run_ground_truth, run_imagined  # noqa: E402
from modo_sim.bench.splits import DEV_FIRST_SEED  # noqa: E402
from modo_sim.bench.world_model_api import load_world_model  # noqa: E402
from modo_sim.physics.mujoco_backend import MujocoBackend  # noqa: E402


def run(world_model: str, specs: list[tuple], seeds: int = 30, first_seed: int = DEV_FIRST_SEED, horizon: int = 150,
        env_id: str = "ModoPushT-v0", th: Thresholds = Thresholds(), log=print) -> dict:
    """Closed-loop imagined rollouts for every policy and seed, scored for plausibility."""
    from modo_sim.bench.fidelity import scene_path

    xml = scene_path(env_id)
    wm = load_world_model(world_model, env_id=env_id)
    backend = MujocoBackend(xml_path=xml)
    shapes, K = Shapes.from_backend(backend), int(wm.context)
    per: dict[str, list] = {}
    for spec in specs:
        pol = make_policy(spec, xml)
        for seed in range(first_seed, first_seed + seeds):
            t0 = time.perf_counter()
            states, frames, pos, deltas, _ = run_ground_truth(pol, seed, horizon, K, True, backend, env_id, n_frames=K)
            poses, _ = run_imagined(pol, wm, states, frames, pos, seed, horizon, backend, gt_deltas=deltas,
                                    in_step=True, target=episode_target(env_id, seed))
            per.setdefault(pol.name, []).append(poses)
            log(f"{pol.name:24s} seed {seed}  ({time.perf_counter() - t0:.0f} s)")
    start = K - 1                                       # from the last context pose: the first imagined step on
    return {
        "description": "Physical plausibility of closed-loop imagined rollouts: shares of imagined steps with "
                       "pusher-block penetration, impossible jumps, or block motion without contact.",
        "world_model": world_model, "world_model_name": getattr(wm, "name", None), "env_id": env_id,
        "protocol": "1.0", "context": K, "horizon": horizon, "seeds": seeds, "first_seed": first_seed,
        "pusher_radius_m": shapes.pusher_radius,
        "policies": {n: plausibility(r, shapes, th, start) for n, r in per.items()},
        "all": plausibility([p for r in per.values() for p in r], shapes, th, start),
    }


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
    p.add_argument("--env-id", default="ModoPushT-v0")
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
    res = run(wm, specs, a.seeds, a.first_seed, a.horizon, a.env_id)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print("\n".join(plausibility_lines(res["all"])))
    print(f"-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

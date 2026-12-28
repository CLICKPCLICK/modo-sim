# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Actuation delay (issue #463): do physics rankings and world-model verdicts hold when commands arrive late?

Real robots act on a command one or more control steps after the policy sends it, and sometimes lose one. Modo's
simulator has no delay, so its rankings may flatter reactive policies. This runs the Fidelity Benchmark on the same
pool with every policy's commands arriving ``d`` control steps (20 ms each) late (``make_policy(("delay", d, drop,
...))``; until a command arrives, and when one is lost, the robot keeps its current command). Physics and the world
model see the same delayed commands. Against ``d = 0`` it reports the physics ranking's change and the world
model's agreement and verdicts at each delay (the comparison of ``benchmarks/control_rate.py``).

    python benchmarks/action_delay.py --world-model kit/world_model/wm.pt --policies kit/policies/*.pt \\
        --expert-eps 0 0.25 0.5 --seeds 30 --delays 0 1 2 4 --out-dir runs/action_delay

Each delay's Fidelity result is written to ``OUT_DIR/delay_<d>.json`` and reused when it exists; inside a delay,
``--resume`` continues from its checkpoint. ``OUT_DIR/action_delay.json`` holds the comparison. ``--drop p`` also
loses each command with probability ``p`` at every delay (seeded per start state).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from control_rate import BASE_HZ, compare, pool_specs  # noqa: E402

from modo_sim.bench.resume import write_json  # noqa: E402


def run_delay(d: int, drop: float, specs: list[tuple], args, out: Path) -> dict:
    """The Fidelity result with commands ``d`` steps late (read from ``out`` if it exists)."""
    if out.exists():
        return json.loads(out.read_text())
    from modo_sim.bench.checkpoint import Checkpoint
    from modo_sim.bench.fidelity import run_benchmark

    wrapped = [("delay", d, drop, *s) for s in specs]
    settings = {"world_model": str(args.world_model), "specs": wrapped, "seeds": args.seeds,
                "first_seed": args.first_seed, "horizon": args.horizon, "protocol": args.protocol}
    cp = Checkpoint.start(out, settings, args.resume)
    res = run_benchmark(str(args.world_model), extra_specs=wrapped, references=False, seeds=args.seeds,
                        first_seed=args.first_seed, horizon=args.horizon, protocol=args.protocol,
                        bootstrap=args.bootstrap, checkpoint=cp, verbose=not args.quiet)
    res["summary"]["action_delay"] = {"steps": d, "seconds": d / BASE_HZ, "drop": drop}
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, res, newline=True)
    return res


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--world-model", required=True)
    p.add_argument("--policies", nargs="*", default=[], help="Diffusion Policy checkpoints")
    p.add_argument("--expert-eps", type=float, nargs="*", default=[0.0, 0.25, 0.5])
    p.add_argument("--no-references", action="store_true", help="leave out random and hold")
    p.add_argument("--delays", type=int, nargs="+", default=[0, 1, 2, 4], help="delays in 20 ms control steps")
    p.add_argument("--drop", type=float, default=0.0, help="probability that a command is lost (every delay)")
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--first-seed", type=int, default=200_000)
    p.add_argument("--horizon", type=int, default=150)
    p.add_argument("--protocol", default="1.0")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--out-dir", type=Path, required=True)
    a = p.parse_args(argv)
    if any(d < 0 for d in a.delays) or not 0.0 <= a.drop < 1.0:
        p.error("delays must be >= 0 and --drop in [0, 1)")
    specs = pool_specs(a.policies, a.expert_eps, not a.no_references)
    if len(specs) < 3:
        p.error("need at least three policies")
    results = {d: run_delay(d, a.drop, specs, a, a.out_dir / f"delay_{d}.json") for d in sorted(set(a.delays))}
    cmp = compare(results, describe=lambda d: {"delay_steps": d, "delay_seconds": d / BASE_HZ, "drop": a.drop})
    cmp["delays"] = cmp.pop("rates")
    cmp["command"] = " ".join(sys.argv if argv is None else ["action_delay.py", *argv])
    write_json(a.out_dir / "action_delay.json", cmp, newline=True)
    for d, r in cmp["delays"].items():
        ph = r["physics_vs_base"]
        print(f"delay {d} ({r['delay_seconds'] * 1000:g} ms): physics ranking vs no delay Spearman {ph['spearman']:.3f}, "
              f"{len(ph['rank_moves'])} policies move; world model Spearman {r['world_model']['spearman']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Cross-embodiment check (issue #427): does adding the arm change physics rankings or world-model verdicts?

Runs the Fidelity Benchmark on the same policy pool and the same start states twice: on the pusher-only Push-T
(``ModoPushT-v0``) and on the SO-ARM100 Push-T (``ModoArmPushT-v0`` [EXPERIMENTAL], where the arm moves the pusher
through inverse kinematics). It then compares, against the pusher-only task, with the comparison of
``benchmarks/control_rate.py``:

* the **physics ranking**: Spearman and Kendall tau-b between the policies' true mean coverages on the two tasks,
  and the policies whose rank moves;
* the **world model's scores** on each task: ranking agreement (Spearman, core Spearman, MMRV) and episode verdicts.

    python benchmarks/cross_embodiment.py --world-model kit/world_model/wm.pt --policies kit/policies/*.pt \\
        --expert-eps 0 0.25 0.5 --seeds 30 --out-dir runs/cross_embodiment

Each task's Fidelity result is written to ``OUT_DIR/<env id>.json`` and skipped when it already exists; inside a
task, ``--resume`` continues an interrupted run from its checkpoint. ``OUT_DIR/cross_embodiment.json`` holds the
comparison; ``--world-model oracle`` compares the two tasks' physics alone.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT))

from control_rate import compare, pool_specs  # noqa: E402

from modo_sim.bench.resume import write_json  # noqa: E402

ENVS = ("ModoPushT-v0", "ModoArmPushT-v0")   # the pusher-only task first: it is the base of the comparison


def run_env(env_id: str, specs: list[tuple], args, out: Path) -> dict:
    """The Fidelity result on ``env_id`` (read from ``out`` if it exists)."""
    if out.exists():
        return json.loads(out.read_text())
    from modo_sim.bench.checkpoint import Checkpoint
    from modo_sim.bench.fidelity import run_benchmark

    settings = {"world_model": str(args.world_model), "specs": specs, "seeds": args.seeds, "env_id": env_id,
                "first_seed": args.first_seed, "horizon": args.horizon, "protocol": args.protocol}
    cp = Checkpoint.start(out, settings, args.resume)
    res = run_benchmark(str(args.world_model), extra_specs=specs, references=False, expert_eps=[], seeds=args.seeds,
                        first_seed=args.first_seed, horizon=args.horizon, protocol=args.protocol, env_id=env_id,
                        bootstrap=args.bootstrap, checkpoint=cp, verbose=not args.quiet)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, res, newline=True)
    return res


def compare_embodiments(results: dict[str, dict]) -> dict:
    """``compare`` of ``benchmarks/control_rate.py`` with the pusher-only task as the base."""
    keyed = {i: results[e] for i, e in enumerate(ENVS)}
    cmp = compare(keyed, describe=lambda i: {"env_id": ENVS[i]})
    cmp["base_env_id"] = ENVS[0]
    del cmp["base_divisor"]
    cmp["envs"] = {ENVS[int(k)]: v for k, v in cmp.pop("rates").items()}
    return cmp


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--world-model", required=True, help="a world model, or oracle for the physics alone")
    p.add_argument("--policies", nargs="*", default=[], help="Diffusion Policy checkpoints")
    p.add_argument("--expert-eps", type=float, nargs="*", default=[0.0, 0.25, 0.5])
    p.add_argument("--no-references", action="store_true", help="leave out random and hold")
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--first-seed", type=int, default=200_000)
    p.add_argument("--horizon", type=int, default=150)
    p.add_argument("--protocol", default="1.0")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--out-dir", type=Path, required=True)
    a = p.parse_args(argv)
    specs = pool_specs(a.policies, a.expert_eps, not a.no_references)
    if len(specs) < 3:
        p.error("need at least three policies")
    results = {e: run_env(e, specs, a, a.out_dir / f"{e}.json") for e in ENVS}
    cmp = compare_embodiments(results)
    cmp["command"] = " ".join(sys.argv if argv is None else ["cross_embodiment.py", *argv])
    write_json(a.out_dir / "cross_embodiment.json", cmp, newline=True)
    for env, r in cmp["envs"].items():
        ph = r["physics_vs_base"]
        print(f"{env}: physics ranking vs {ENVS[0]} Spearman {ph['spearman']:.3f}, {len(ph['rank_moves'])} policies "
              f"move; world model Spearman {r['world_model']['spearman']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

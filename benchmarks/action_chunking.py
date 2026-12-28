# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Action chunking (issue #492): does evaluator bias depend on how many actions a policy executes open-loop?

Diffusion Policy predicts a chunk of ``Tp`` actions and executes the first ``Ta`` before it re-plans; chunked
behaviour cloning does the same with ``chunk`` and ``execute``. This runs the Fidelity Benchmark on the same pool
and start states with every learned policy executing ``n`` actions per plan (``make_policy(("chunk", n, ...))``),
for each ``n`` of ``--horizons``, and once as the policies are (setting ``default``). Scripted and reference
policies (expert, random, hold) re-plan every step anyway; they stay in the pool unchanged so the rankings are over
the same policies. It then compares every setting with the default, as ``benchmarks/control_rate.py`` does:

* the **physics ranking**: Spearman and Kendall tau-b between the policies' true mean coverages at horizon ``n``
  and at their default horizon, and the policies whose rank moves;
* the **world model's scores**: ranking agreement (Spearman, core Spearman, MMRV), mean absolute gap and the
  episode verdicts (kappa, agreement, false-pass and false-fail rates) at each horizon.

    python benchmarks/action_chunking.py --world-model kit/world_model/wm.pt --policies kit/policies/*.pt \\
        --expert-eps 0 0.25 0.5 --seeds 30 --horizons 1 4 8 16 --out-dir runs/action_chunking

Each setting's Fidelity result is written to ``OUT_DIR/exec_<n>.json`` (``exec_default.json`` for the default)
and skipped when it already exists; inside a setting, ``--resume`` continues from its checkpoint.
``OUT_DIR/action_chunking.json`` holds the comparison.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))

from control_rate import compare  # noqa: E402

from modo_sim.bench.resume import write_json  # noqa: E402

DEFAULT = 0          # the key of the as-is setting in the comparison
LEARNED = ("dp", "bc")


def pool_specs(dp, bc, expert_eps, references: bool) -> list[tuple]:
    specs: list[tuple] = [("dp", str(p)) for p in dp] + [("bc", str(p)) for p in bc]
    specs += [("expert", float(e)) for e in expert_eps]
    if references:
        specs += [("random",), ("hold",)]
    return specs


def wrap(specs: list[tuple], n: int) -> list[tuple]:
    """The pool at execution horizon ``n``: learned policies wrapped, the others unchanged; ``n == DEFAULT``: as is."""
    return [("chunk", n, *s) if n != DEFAULT and s[0] in LEARNED else s for s in specs]


def run_setting(n: int, specs: list[tuple], args, out: Path) -> dict:
    """The Fidelity result at execution horizon ``n`` (read from ``out`` if it exists)."""
    if out.exists():
        return json.loads(out.read_text())
    from modo_sim.bench.checkpoint import Checkpoint
    from modo_sim.bench.fidelity import run_benchmark

    wrapped = wrap(specs, n)
    settings = {"world_model": str(args.world_model), "specs": wrapped, "seeds": args.seeds,
                "first_seed": args.first_seed, "horizon": args.horizon, "protocol": args.protocol}
    cp = Checkpoint.start(out, settings, args.resume)
    res = run_benchmark(str(args.world_model), extra_specs=wrapped, references=False, seeds=args.seeds,
                        first_seed=args.first_seed, horizon=args.horizon, protocol=args.protocol,
                        bootstrap=args.bootstrap, checkpoint=cp, verbose=not args.quiet)
    res["summary"]["action_chunking"] = {"execute": None if n == DEFAULT else n,
                                         "wrapped": [list(s) for s in wrapped if s[0] == "chunk"]}
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, res, newline=True)
    return res


def describe(n: int) -> dict:
    return {"execute": "default" if n == DEFAULT else n}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--world-model", required=True)
    p.add_argument("--policies", nargs="*", default=[], help="Diffusion Policy checkpoints")
    p.add_argument("--bc", nargs="*", default=[], help="chunked behaviour-cloning checkpoints (training/train_bc.py)")
    p.add_argument("--expert-eps", type=float, nargs="*", default=[0.0, 0.25, 0.5])
    p.add_argument("--no-references", action="store_true", help="leave out random and hold")
    p.add_argument("--horizons", type=int, nargs="+", default=[1, 4, 8, 16],
                   help="actions executed open-loop per plan by every learned policy")
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--first-seed", type=int, default=200_000)
    p.add_argument("--horizon", type=int, default=150)
    p.add_argument("--protocol", default="1.0")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--out-dir", type=Path, required=True)
    a = p.parse_args(argv)
    if any(n < 1 for n in a.horizons):
        p.error("horizons must be >= 1")
    if not (a.policies or a.bc):
        p.error("need at least one learned policy (--policies or --bc): only they execute chunks")
    specs = pool_specs(a.policies, a.bc, a.expert_eps, not a.no_references)
    if len(specs) < 3:
        p.error("need at least three policies")
    settings = [DEFAULT, *sorted(set(a.horizons))]
    results = {n: run_setting(n, specs, a, a.out_dir / f"exec_{'default' if n == DEFAULT else n}.json")
               for n in settings}
    cmp = compare(results, describe=describe, base=DEFAULT)
    cmp["horizons"] = cmp.pop("rates")
    cmp["base"] = "default"
    del cmp["base_divisor"]
    cmp["command"] = " ".join(sys.argv if argv is None else ["action_chunking.py", *argv])
    write_json(a.out_dir / "action_chunking.json", cmp, newline=True)
    for n, r in cmp["horizons"].items():
        ph, wm = r["physics_vs_base"], r["world_model"]
        print(f"execute {r['execute']}: physics ranking vs default Spearman {ph['spearman']:.3f}, "
              f"{len(ph['rank_moves'])} policies move; world model Spearman {wm['spearman']}, "
              f"verdict kappa {wm['verdicts'].get('kappa')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

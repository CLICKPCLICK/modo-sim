# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Control-rate sensitivity (issue #491): do physics rankings and world-model verdicts hold when policies act slower?

Real robots often run a policy slower than Modo's 50 Hz controller. This runs the Fidelity Benchmark on the same
pool at several policy rates: at rate divisor ``k`` each policy is asked every ``k`` control steps and its position
target is held in between (``make_policy(("rate", k, ...))``), while physics and the world model keep their 20 ms
steps and the 150-step horizon (3 s). It then compares, against the default rate:

* the **physics ranking**: Spearman and Kendall tau-b between the policies' true mean coverages at rate ``k`` and
  at the default rate, and the policies whose rank moves;
* the **world model's scores**: the ranking agreement (core Spearman, MMRV) and the episode verdicts at each rate.

    python benchmarks/control_rate.py --world-model kit/world_model/wm.pt --policies kit/policies/*.pt \\
        --expert-eps 0 0.25 0.5 --seeds 30 --divisors 1 2 5 --out-dir runs/control_rate

Each rate's Fidelity result is written to ``OUT_DIR/rate_<k>.json`` and skipped when it already exists; inside a
rate, ``--resume`` continues an interrupted run from its checkpoint (``OUT_DIR/rate_<k>.json.partial.sqlite3``).
``OUT_DIR/control_rate.json`` holds the comparison.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modo_sim.bench.metrics import kendall_tau_b, spearman  # noqa: E402
from modo_sim.bench.resume import write_json  # noqa: E402

BASE_HZ = 50.0


def pool_specs(policies, expert_eps, references: bool) -> list[tuple]:
    specs: list[tuple] = [("dp", str(p)) for p in policies] + [("expert", float(e)) for e in expert_eps]
    if references:
        specs += [("random",), ("hold",)]
    return specs


def base_name(name: str) -> str:
    """The policy's name without the rate suffix ``@25Hz``, the delay suffix ``+delay2`` / ``+delay2-drop0.1`` or the
    execution-horizon suffix ``@exec4``."""
    return re.sub(r"(@[0-9.]+Hz|\+delay[0-9]+(-drop[0-9.]+)?|@exec[0-9]+)$", "", name)


def run_rate(k: int, specs: list[tuple], args, out: Path) -> dict:
    """The Fidelity result at rate divisor ``k`` (read from ``out`` if it exists)."""
    if out.exists():
        return json.loads(out.read_text())
    from modo_sim.bench.checkpoint import Checkpoint
    from modo_sim.bench.fidelity import run_benchmark

    wrapped = [("rate", k, *s) for s in specs]
    settings = {"world_model": str(args.world_model), "specs": wrapped, "seeds": args.seeds,
                "first_seed": args.first_seed, "horizon": args.horizon, "protocol": args.protocol}
    cp = Checkpoint.start(out, settings, args.resume)
    res = run_benchmark(str(args.world_model), extra_specs=wrapped, references=False, seeds=args.seeds,
                        first_seed=args.first_seed, horizon=args.horizon, protocol=args.protocol,
                        bootstrap=args.bootstrap, checkpoint=cp, verbose=not args.quiet)
    res["summary"]["control_rate"] = {"divisor": k, "policy_hz": BASE_HZ / k, "control_hz": BASE_HZ}
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, res, newline=True)        # as the Fidelity CLI writes results (atomic)
    return res


def compare(results: dict[int, dict], describe=lambda k: {"policy_hz": BASE_HZ / k}, base: int | None = None) -> dict:
    """Physics ranking and world-model scores at each setting, against the smallest key (the default setting) or
    ``base`` when given.

    ``describe(k)`` gives the fields that say what setting ``k`` is (default: the policy rate for divisor ``k``);
    ``benchmarks/action_delay.py`` and ``benchmarks/action_chunking.py`` pass their own."""
    base_k = min(results) if base is None else base
    if base_k not in results:
        raise ValueError(f"no result for the base setting {base_k}")
    def scores(res, key):
        return {base_name(r["policy"]): float(r[key]) for r in res["policies"]}
    g0 = scores(results[base_k], "gt_final_coverage")
    names = sorted(g0)
    out: dict = {"base_divisor": base_k, "policies": names, "rates": {}}
    for k, res in sorted(results.items()):
        g, w = scores(res, "gt_final_coverage"), scores(res, "wm_final_coverage")
        if sorted(g) != names:
            raise ValueError(f"rate divisor {k}: the pool differs from the base rate's")
        a, b = np.array([g0[n] for n in names]), np.array([g[n] for n in names])
        r0 = {n: i for i, n in enumerate(sorted(names, key=lambda n: -g0[n]))}
        rk = {n: i for i, n in enumerate(sorted(names, key=lambda n: -g[n]))}
        s = res["summary"]
        core = s.get("core", {})
        verdicts = s.get("verdicts") or {}
        out["rates"][str(k)] = {
            **describe(k),
            "physics_vs_base": {"spearman": float(spearman(a, b)), "kendall_tau_b": float(kendall_tau_b(a, b)),
                                "rank_moves": {n: rk[n] - r0[n] for n in names if rk[n] != r0[n]},
                                "mean_coverage": {n: g[n] for n in names}},
            "world_model": {"spearman": s.get("spearman"), "core_spearman": core.get("spearman"),
                            "mmrv": s.get("mmrv"), "mean_abs_gap": s.get("mean_abs_gap"),
                            "verdicts": {key: verdicts.get(key) for key in ("kappa", "agreement", "false_pass_rate",
                                                                            "false_fail_rate")
                                         if key in verdicts},
                            "wm_mean_coverage": {n: w[n] for n in names}}}
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--world-model", required=True)
    p.add_argument("--policies", nargs="*", default=[], help="Diffusion Policy checkpoints")
    p.add_argument("--expert-eps", type=float, nargs="*", default=[0.0, 0.25, 0.5])
    p.add_argument("--no-references", action="store_true", help="leave out random and hold")
    p.add_argument("--divisors", type=int, nargs="+", default=[1, 2, 5],
                   help="policy asked every k control steps: 1 = 50 Hz (default rate), 2 = 25 Hz, 5 = 10 Hz")
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--first-seed", type=int, default=200_000)
    p.add_argument("--horizon", type=int, default=150)
    p.add_argument("--protocol", default="1.0")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--out-dir", type=Path, required=True)
    a = p.parse_args(argv)
    if any(k < 1 for k in a.divisors):
        p.error("divisors must be >= 1")
    specs = pool_specs(a.policies, a.expert_eps, not a.no_references)
    if len(specs) < 3:
        p.error("need at least three policies")
    results = {k: run_rate(k, specs, a, a.out_dir / f"rate_{k}.json") for k in sorted(set(a.divisors))}
    cmp = compare(results)
    cmp["command"] = " ".join(sys.argv if argv is None else ["control_rate.py", *argv])
    write_json(a.out_dir / "control_rate.json", cmp, newline=True)
    for k, r in cmp["rates"].items():
        ph = r["physics_vs_base"]
        print(f"{r['policy_hz']:g} Hz: physics ranking vs base Spearman {ph['spearman']:.3f}, "
              f"{len(ph['rank_moves'])} policies move; world model Spearman {r['world_model']['spearman']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

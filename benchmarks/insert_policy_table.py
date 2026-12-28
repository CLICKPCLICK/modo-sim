# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Success rates of the insertion task's scripted families on a small seed set (issue #418).

``ModoInsert-v0`` has two scripted policy families: ``insertctl`` (press at the yaw-aligned point) and ``spiral``
(press while a spiral search sweeps the pressing point around it). This runs both at the given noise levels with
the physics oracle on the benchmark's start states and prints each policy's success rate (final coverage at least
the task's threshold) and mean final coverage:

    python benchmarks/insert_policy_table.py --eps 0 0.25 0.5 --seeds 20 --out insert_policies.json

The result is a Fidelity result (``--out``); ``--resume`` continues an interrupted run.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modo_sim.bench.resume import write_json  # noqa: E402

ENV_ID = "ModoInsert-v0"
FAMILIES = ("insertctl", "spiral")


def table_rows(result: dict) -> list[dict]:
    from modo_sim.bench.metrics import success_coverage

    thr = success_coverage(ENV_ID)
    return [{"policy": r["policy"], "success_rate": float(np.mean(np.asarray(r["gt_final_coverage_per_seed"]) >= thr)),
             "mean_final_coverage": float(r["gt_final_coverage"])} for r in result["policies"]]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--eps", type=float, nargs="+", default=[0.0, 0.25, 0.5])
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--first-seed", type=int, default=200_000)
    p.add_argument("--horizon", type=int, default=150)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    from modo_sim.bench.checkpoint import Checkpoint
    from modo_sim.bench.fidelity import run_benchmark

    specs = [(f, float(e)) for f in FAMILIES for e in a.eps]
    cp = Checkpoint.start(a.out, {"specs": specs, "seeds": a.seeds, "first_seed": a.first_seed,
                                  "horizon": a.horizon}, a.resume)
    res = run_benchmark("oracle", extra_specs=specs, references=False, expert_eps=[], seeds=a.seeds,
                        first_seed=a.first_seed, horizon=a.horizon, env_id=ENV_ID, bootstrap=0, checkpoint=cp,
                        verbose=False)
    write_json(a.out, res, newline=True)
    print("| policy | success rate | mean final coverage |\n|---|---:|---:|")
    for r in table_rows(res):
        print(f"| {r['policy']} | {r['success_rate']:.2f} | {r['mean_final_coverage']:.3f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

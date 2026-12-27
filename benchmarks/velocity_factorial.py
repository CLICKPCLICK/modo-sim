# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The velocity channel as a 2 x 2 factorial: pusher velocity x block velocity (issue #374).

Policies inside a world model read two velocities: the pusher's and the block's. Each can be *true* or estimated by
finite differences (*fd*). The earlier paired comparison (runs 91a-91d against 92a, 79d, 79e, 92b) changed only the
pusher's (the controller velocity; ``benchmarks/velocity_channel_comparison.py``), so it cannot tell the two
factors apart. This script takes result files that
share the same physics episodes and reports, per model, the paired change of verdict kappa and false-fail rate for
each factor and their interaction, with 95% intervals from start states resampled jointly for all cells.

Levels:

* pusher ``true``: the simulator's velocity (physics oracle, ``oracle-velocity:pusher|both``), or for a learned
  world model the controller velocity (``--velocity controller``: the pusher's response to the known position
  controller, exact without contact). Learned models have no true velocity of their own.
* block ``true``: the simulator's velocity; only the physics oracle has it (``oracle-velocity:block|both``).
* ``fd``: finite differences over the last control step, the benchmark's default.

With all four cells for a model: main effect of a factor = mean over the other factor's levels of (true - fd);
interaction = (TT - fd,T) - (T,fd - fd,fd), i.e. whether the pusher's effect depends on the block's channel. With
two cells that differ in one factor, the simple effect of that factor. Policies whose names contain ``pose_only``
(the velocity-free pool of #240) read no velocity; when present, they are also reported on their own as a control.

    python benchmarks/velocity_factorial.py --cell oracle:true:true=both.json --cell oracle:true:fd=pusher.json \
        --cell oracle:fd:true=block.json --cell oracle:fd:fd=none.json --out velocity_factorial.json

The Kaggle notebook ``research/notebooks/runs/kaggle_velocity_factorial_oracle_cpu.ipynb`` makes the oracle's four
files (``--world-model oracle-velocity:{both,pusher,block,none}`` on one ground-truth cache) and runs this script.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modo_sim.bench.metrics import SUCCESS_COVERAGE  # noqa: E402
from modo_sim.bench.verdicts import verdicts_from_rows  # noqa: E402

RESULTS = ROOT / "research" / "results"
LEVELS = ("true", "fd")
METRICS = ("kappa", "false_fail_rate")
RESAMPLES, SEED = 2000, 0

def load(path: str | Path) -> list[dict]:
    p = Path(path)
    return json.loads((p if p.exists() else RESULTS / p).read_text(encoding="utf-8"))["policies"]


def aligned(cells: dict[tuple[str, str], list[dict]]) -> tuple[list[str], np.ndarray, dict]:
    """Policy order, the shared physics scores (P, S), and each cell's imagined scores; refuses unpaired files."""
    first = next(iter(cells.values()))
    order = sorted(r["policy"] for r in first)
    def arr(rows, key):
        by = {r["policy"]: r[key] for r in rows}
        return np.array([by[n] for n in order], float)
    G = arr(first, "gt_final_coverage_per_seed")
    W = {}
    for cell, rows in cells.items():
        if sorted(r["policy"] for r in rows) != order:
            raise ValueError(f"cell {cell}: other policies than the first file")
        if not np.array_equal(arr(rows, "gt_final_coverage_per_seed"), G):
            raise ValueError(f"cell {cell}: physics scores differ from the first file, so not the same episodes")
        W[cell] = arr(rows, "wm_final_coverage_per_seed")
    return order, G, W


def _metrics(names: list[str], G: np.ndarray, Wc: np.ndarray, idx: np.ndarray | None = None) -> dict:
    if idx is not None:
        G, Wc = G[:, idx], Wc[:, idx]
    rows = [{"policy": n, "gt": list(g), "wm": list(w)} for n, g, w in zip(names, G, Wc)]
    v = verdicts_from_rows(rows, "gt", "wm", SUCCESS_COVERAGE)
    return {m: (None if v is None or v.get(m) is None else float(v[m])) for m in METRICS}


def effects(m: dict[tuple[str, str], dict]) -> dict:
    """Factor effects from the cells present (see the module docstring); one entry per metric."""
    out: dict = {}
    for k in METRICS:
        v = {c: m[c][k] for c in m}
        if any(x is None for x in v.values()):
            continue
        e = {}
        if len(v) == 4:
            e["pusher"] = ((v["true", "true"] - v["fd", "true"]) + (v["true", "fd"] - v["fd", "fd"])) / 2
            e["block"] = ((v["true", "true"] - v["true", "fd"]) + (v["fd", "true"] - v["fd", "fd"])) / 2
            e["interaction"] = (v["true", "true"] - v["fd", "true"]) - (v["true", "fd"] - v["fd", "fd"])
        else:
            for (pa, ba), (pb, bb) in ((a, b) for a in v for b in v if a < b):
                if ba == bb and pa != pb:
                    t, f = ((pa, ba), (pb, bb)) if pa == "true" else ((pb, bb), (pa, ba))
                    e[f"pusher (block {ba})"] = v[t] - v[f]
                if pa == pb and ba != bb:
                    t, f = ((pa, ba), (pb, bb)) if ba == "true" else ((pb, bb), (pa, ba))
                    e[f"block (pusher {pa})"] = v[t] - v[f]
        out[k] = e
    return out


def analyse_model(names: list[str], G: np.ndarray, W: dict, resamples: int = RESAMPLES, seed: int = SEED) -> dict:
    point_cells = {c: _metrics(names, G, w) for c, w in W.items()}
    point = effects(point_cells)
    rng = np.random.default_rng(seed)
    S = G.shape[1]
    boot: dict = {k: {e: [] for e in point.get(k, {})} for k in METRICS}
    for _ in range(resamples):
        idx = rng.integers(0, S, S)
        b = effects({c: _metrics(names, G, w, idx) for c, w in W.items()})
        for k, es in b.items():
            for e, x in es.items():
                if e in boot[k]:
                    boot[k][e].append(x)
    eff = {k: {e: {"value": x, "ci95": [float(np.percentile(boot[k][e], 2.5)), float(np.percentile(boot[k][e], 97.5))]
                   if boot[k][e] else None, "n_resamples": len(boot[k][e])}
               for e, x in es.items()} for k, es in point.items()}
    return {"cells": {f"pusher_{p}__block_{b}": v for (p, b), v in point_cells.items()}, "effects": eff}


def analyse(design: dict[str, dict[tuple[str, str], str]], resamples: int = RESAMPLES, seed: int = SEED) -> dict:
    out = {"description": "Paired change of verdict kappa and false-fail rate when the pusher's or the block's "
                          "velocity is true instead of finite differences (start states resampled jointly for "
                          "all cells; 95% intervals). For learned models the pusher's 'true' level is the "
                          "controller velocity; only the physics oracle has a true block velocity.",
           "resamples": resamples, "seed": seed, "models": {}}
    for model, cells in design.items():
        names, G, W = aligned({c: load(f) for c, f in cells.items()})
        entry = {"files": {f"pusher_{p}__block_{b}": f for (p, b), f in cells.items()},
                 "n_policies": len(names), "n_start_states": int(G.shape[1]),
                 "all_policies": analyse_model(names, G, W, resamples, seed)}
        pose = [i for i, n in enumerate(names) if "pose_only" in n]
        if pose:
            rest = [i for i in range(len(names)) if i not in pose]
            for label, ix in (("velocity_reading_policies", rest), ("pose_only_policies", pose)):
                entry[label] = analyse_model([names[i] for i in ix], G[ix], {c: w[ix] for c, w in W.items()},
                                             resamples, seed)
        out["models"][model] = entry
    return out


def _parse_cell(arg: str) -> tuple[str, tuple[str, str], str]:
    """``model:pusher_level:block_level=file``"""
    left, f = arg.split("=", 1)
    model, p, b = left.split(":")
    if p not in LEVELS or b not in LEVELS:
        raise ValueError(f"levels must be one of {LEVELS}: {arg}")
    return model, (p, b), f


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cell", action="append", required=True, metavar="MODEL:PUSHER:BLOCK=FILE",
                    help="a cell (levels true or fd); repeat, at least two per model")
    ap.add_argument("--resamples", type=int, default=RESAMPLES)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    design: dict = {}
    for c in a.cell:
        model, cell, f = _parse_cell(c)
        design.setdefault(model, {})[cell] = f
    res = analyse(design, a.resamples, a.seed)
    for model, e in res["models"].items():
        if not e["all_policies"]["effects"]:
            print(f"{model}: no effects (kappa or the false-fail rate is undefined in a cell, e.g. no episode succeeds)")
        for k, es in e["all_policies"]["effects"].items():
            for name, x in es.items():
                ci = x["ci95"]
                print(f"{model:16s} {k:16s} {name:22s} {x['value']:+.3f}"
                      + (f" [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else ""))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
        print(f"-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

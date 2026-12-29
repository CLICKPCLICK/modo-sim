# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Cost-accuracy frontier (issue #477): what an imagined episode costs on CPU against how faithfully each world
model ranks policies.

For every model in the config (``benchmarks/cost_frontier_models.json`` by default) this:

1. measures the wall clock per imagined episode with the profiler (``modo_sim.bench.cost.measure``: a short
   benchmark run on CPU, policy time left out) and the PyTorch FLOPs per imagined step
   (``modo_sim.bench.cost.flops_per_step``; ``None`` for models that compute outside PyTorch);
2. reads its fidelity from committed Fidelity results (``results`` in the config): the mean core Spearman over the
   files and their MMRV, so no number is typed by hand;
3. marks the cost-accuracy frontier and writes the JSON (``--out``), the plot (``--plot``, with alt text) and the
   table into the generated block of ``docs/benchmark/cost-frontier.md``.

Config: ``{"models": [{"label": ..., "world_model": <load_world_model spec>, "env": {VAR: value}, "results":
[result files]}]}``; ``env`` sets environment variables while that model is measured (checkpoint paths), and
``results`` are paths relative to the repository. Each model's measurement is kept in ``<out>.partial.json`` and
reused when the command runs again (``--fresh`` measures again).

    python benchmarks/cost_frontier.py --seeds 5 --horizon 150 \\
        --model "World Model v0 (large, 20% expert data)=runs/wm_big_mix20_s0/wm.pt"
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modo_sim.bench import cost  # noqa: E402
from modo_sim.bench.resume import write_json  # noqa: E402

CONFIG = ROOT / "benchmarks" / "cost_frontier_models.json"
OUT = ROOT / "research" / "results" / "analysis" / "cost_frontier.json"
PLOT = ROOT / "docs" / "assets" / "cost_frontier.png"
DOC = ROOT / "docs" / "benchmark" / "cost-frontier.md"
BLOCK = re.compile(r"(<!-- cost-frontier -->\n)(.*?)(<!-- /cost-frontier -->)", re.S)
XLABEL = "CPU seconds per imagined episode"
YLABEL = "core Spearman with physics"


@contextlib.contextmanager
def env_vars(values: dict):
    old = {k: os.environ.get(k) for k in values}
    os.environ.update({k: str(v) for k, v in values.items()})
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def fidelity(results: list[str], root: Path = ROOT) -> dict:
    """Mean core Spearman and MMRV over committed Fidelity result files (and how many there were)."""
    if not results:
        raise ValueError("a model needs at least one Fidelity result file")
    core, mmrv, pools = [], [], set()
    for rel in results:
        d = json.loads((root / rel).read_text())
        s = d["summary"]
        pools.add(pool_of(d))
        c = (s.get("core") or {}).get("spearman")
        if c is None or s.get("mmrv") is None:
            raise ValueError(f"{rel}: no core Spearman or MMRV in its summary")
        core.append(float(c))
        mmrv.append(float(s["mmrv"]))
    if len(pools) != 1:
        raise ValueError(f"result files of one model must share the pool and start states: {sorted(pools)}")
    return {"core_spearman": float(np.mean(core)), "mmrv": float(np.mean(mmrv)), "n_results": len(results),
            "results": list(results), "pool": pools.pop()}


def pool_of(d: dict) -> tuple:
    """What a result file was scored on: the policies (names), first start state, start states and horizon."""
    s = d["summary"]
    names = tuple(sorted(r["policy"] for r in d["policies"]))
    n = len(d["policies"][0].get("gt_final_coverage_per_seed", [])) if d["policies"] else 0
    return (names, s.get("first_seed"), n, s.get("horizon"))


def table(rows: list[dict], alt: str, plot_rel: str) -> str:
    lines = [f"![{alt}]({plot_rel})", "",
             "| World model | Seconds per imagined episode | Seconds per world-model step | PyTorch FLOPs per step "
             "| Core Spearman | MMRV | Frontier |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in sorted(rows, key=lambda r: r["seconds_per_imagined_episode"]):
        fl = "n/a" if r["flops_per_step"] is None else f"{r['flops_per_step']:.3g}"
        lines.append(f"| {r['label']} | {r['seconds_per_imagined_episode']:.3g} | "
                     f"{r['world_model_seconds_per_step']:.3g} | {fl} | {r['core_spearman']:.2f} | {r['mmrv']:.3f} | "
                     f"{'yes' if r['frontier'] else ''} |")
    phys = [r["seconds_per_physics_episode"] for r in rows if r.get("seconds_per_physics_episode")]
    if phys:
        lines += ["", f"Physics itself (MuJoCo, rendering included) took {np.median(phys):.3g} s per episode on the "
                      "same machine (median over the runs above)."]
    return "\n".join(lines) + "\n"


def run(a) -> dict:
    cfg = json.loads(Path(a.config).read_text())
    over = dict(kv.split("=", 1) for kv in a.model)
    unknown = set(over) - {m["label"] for m in cfg["models"]}
    if unknown:
        raise ValueError(f"--model for labels not in the config: {sorted(unknown)}")
    for m in cfg["models"]:
        m["world_model"] = over.get(m["label"], m["world_model"])
        if m["world_model"] == "REQUIRED":
            raise ValueError(f"{m['label']}: pass the checkpoint that produced its results with "
                             f"--model '{m['label']}=SPEC'")
    fids = {m["label"]: fidelity(m["results"], Path(a.root)) for m in cfg["models"]}
    if len({tuple(map(str, f["pool"])) for f in fids.values()}) != 1:
        raise ValueError("every model on one frontier must be scored on the same pool and start states")
    partial = Path(str(a.out) + ".partial.json")
    done = {} if a.fresh or not partial.exists() else json.loads(partial.read_text())
    rows = []
    for m in cfg["models"]:
        key = f"{m['label']}|{m['world_model']}|{a.seeds}|{a.horizon}"
        if key not in done:
            with env_vars(m.get("env", {})):
                c = cost.measure(m["world_model"], seeds=a.seeds, horizon=a.horizon)
                c["flops_per_step"] = cost.flops_per_step(m["world_model"], steps=a.flop_steps)
            done[key] = c
            partial.parent.mkdir(parents=True, exist_ok=True)
            partial.write_text(json.dumps(done, indent=1) + "\n")
        f = {k: v for k, v in fids[m["label"]].items() if k != "pool"}
        rows.append({"label": m["label"], "world_model": m["world_model"], **done[key], **f})
    pts = [{"label": r["label"], "cost": r["seconds_per_imagined_episode"], "fidelity": r["core_spearman"]}
           for r in rows]
    for r, on in zip(rows, cost.frontier(pts)):
        r["frontier"] = on
    alt = cost.plot(pts, a.plot, XLABEL, YLABEL)
    res = {"note": "Seconds are wall clock on the machine in each row (machine-specific); fidelity is from the "
                   "committed result files listed per row.",
           "x": XLABEL, "y": YLABEL, "plot": str(Path(a.plot)), "alt_text": alt,
           "setting": {"seeds": a.seeds, "horizon": a.horizon, "flop_steps": a.flop_steps, "config": str(a.config)},
           "rows": rows}
    write_json(Path(a.out), res, newline=True)
    if a.doc:
        doc = Path(a.doc).read_text(encoding="utf-8")
        if not BLOCK.search(doc):
            raise ValueError(f"{a.doc} has no <!-- cost-frontier --> block")
        rel = os.path.relpath(Path(a.plot).resolve(), Path(a.doc).resolve().parent).replace(os.sep, "/")
        Path(a.doc).write_text(BLOCK.sub(lambda mt: mt.group(1) + table(rows, alt, rel) + mt.group(3), doc),
                               encoding="utf-8")
    partial.unlink(missing_ok=True)
    return res


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--seeds", type=int, default=5, help="start states of the profiled run per model")
    p.add_argument("--horizon", type=int, default=150)
    p.add_argument("--flop-steps", type=int, default=20)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--plot", type=Path, default=PLOT)
    p.add_argument("--doc", type=Path, default=DOC, help="page with a <!-- cost-frontier --> block ('' to skip)")
    p.add_argument("--fresh", action="store_true", help="measure every model again")
    p.add_argument("--model", action="append", default=[], metavar="LABEL=SPEC",
                   help="world-model spec for a config label (checkpoint paths); repeatable")
    p.add_argument("--root", type=Path, default=ROOT, help="where the result paths in the config are relative to")
    a = p.parse_args(argv)
    if a.seeds < 1 or a.horizon < 1 or a.flop_steps < 1:
        p.error("seeds, horizon and flop steps must be >= 1")
    if str(a.doc) in ("", "."):
        a.doc = None
    res = run(a)
    for r in res["rows"]:
        print(f"{r['label']:32s} {r['seconds_per_imagined_episode']:.4f} s/episode  core Spearman "
              f"{r['core_spearman']:.2f}{'  frontier' if r['frontier'] else ''}")
    print(res["alt_text"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

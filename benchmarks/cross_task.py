# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Cross-task transfer: how a world model trained on Push-T scores on Push-L, Push-U and Push-T with posts (#252).

Input: standard fidelity result files (``benchmarks/fidelity.py`` / ``modo-eval``, Protocol 1.0), one per world model
and task, all with the same policy pool (the scripted planner at graded noise plus random and hold, which runs on
every pushing task; the Push-T Diffusion Policy checkpoints do not). The Push-T file of each model is the in-domain
reference. Output: per model and task the ranking and verdict metrics, the change from the reference, the mean
imagined-minus-true coverage, and where rankings break (policy pairs physics orders one way and the model the other).

    python benchmarks/cross_task.py --results out/*.json --out cross_task.json

Nothing here changes a metric: Spearman and the core metrics are ``modo_sim.bench.metrics``; verdicts are
``modo_sim.bench.verdicts.verdicts_from_rows`` with the benchmark's success threshold.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modo_sim.bench.metrics import SUCCESS_COVERAGE, core_metrics, spearman  # noqa: E402
from modo_sim.bench.verdicts import verdicts_from_rows  # noqa: E402

REFERENCE_ENV = "ModoPushT-v0"
TIE = 0.02          # physics coverage gaps below this are treated as ties when listing flipped pairs


def label_from_path(path: Path) -> str | None:
    """The model label in a file name ``fidelity_<model>_on_<task>...json`` (the notebook's names), else None.

    Every checkpoint is called ``wm.pt``, so the result's own world-model name cannot tell the models apart."""
    m = re.match(r"fidelity_(.+?)_on_", Path(path).name)
    return m.group(1) if m else None


def _model(doc: dict) -> str:
    if doc.get("_label"):
        return str(doc["_label"])
    s = doc.get("summary", {})
    return str(s.get("world_model_name") or s.get("world_model") or doc.get("world_model") or "?")


def _env(doc: dict) -> str:
    return str(doc.get("summary", {}).get("env_id") or doc.get("env_id") or REFERENCE_ENV)


def _protocol(doc: dict) -> str | None:
    s = doc.get("summary", {})
    v = s.get("protocol_version") or s.get("protocol")
    return None if v is None else str(v)


def flipped_pairs(rows: list[dict], tie: float = TIE) -> list[dict]:
    """Policy pairs that physics orders one way and the model the other (physics gaps below ``tie`` left out)."""
    out = []
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            dg = a["gt_final_coverage"] - b["gt_final_coverage"]
            dw = a["wm_final_coverage"] - b["wm_final_coverage"]
            if abs(dg) >= tie and dg * dw < 0:
                hi, lo = (a, b) if dg > 0 else (b, a)
                out.append({"better_in_physics": hi["policy"], "worse_in_physics": lo["policy"],
                            "physics_gap": round(abs(dg), 4), "imagined_gap": round(-abs(dw), 4)})
    return sorted(out, key=lambda p: -p["physics_gap"])


def task_metrics(doc: dict) -> dict:
    """Ranking and verdict metrics of one result file, recomputed from its per-policy rows."""
    rows = doc["policies"]
    gt = [r["gt_final_coverage"] for r in rows]
    wm = [r["wm_final_coverage"] for r in rows]
    bias = {r["policy"]: round(r["wm_final_coverage"] - r["gt_final_coverage"], 4) for r in rows}
    core = core_metrics(rows)
    out = {"n_policies": len(rows), "seeds": doc.get("summary", {}).get("seeds"),
           "spearman": spearman(gt, wm), "core_spearman": core["spearman"], "mmrv": core["mmrv"],
           "mean_bias": float(np.mean([r["wm_final_coverage"] - r["gt_final_coverage"] for r in rows])),
           "bias": bias, "worst_policy": max(bias, key=lambda k: abs(bias[k])),
           "flipped_pairs": flipped_pairs(rows)}
    v = verdicts_from_rows(rows, "gt_final_coverage_per_seed", "wm_final_coverage_per_seed", SUCCESS_COVERAGE)
    if v is not None:
        out |= {"kappa": v["kappa"], "agreement": v["agreement"], "false_fail_rate": v["false_fail_rate"],
                "false_pass_rate": v["false_pass_rate"]}
    return out


def analyse(docs: list[dict], reference_env: str = REFERENCE_ENV) -> dict:
    """Group result files by world model and task, check they are comparable, and compare each task to the reference."""
    protocols = {_protocol(d) for d in docs}
    if len(protocols) > 1:
        raise ValueError(f"result files use different protocols: {sorted(map(str, protocols))}")
    models: dict[str, dict[str, dict]] = {}
    for d in docs:
        m, e = _model(d), _env(d)
        if e in models.setdefault(m, {}):
            raise ValueError(f"two result files for {m} on {e}")
        models[m][e] = d
    result: dict = {"protocol": protocols.pop(), "reference_env": reference_env, "models": {}}
    for m, by_env in sorted(models.items()):
        pools = {e: sorted(r["policy"] for r in d["policies"]) for e, d in by_env.items()}
        if len({tuple(p) for p in pools.values()}) > 1:
            raise ValueError(f"{m}: the tasks use different policy pools {pools}; compare like with like")
        tasks = {e: task_metrics(d) for e, d in sorted(by_env.items())}
        ref = tasks.get(reference_env)
        for e, t in tasks.items():
            if ref is not None and e != reference_env:
                t["spearman_change"] = t["spearman"] - ref["spearman"]
                if t.get("kappa") is not None and ref.get("kappa") is not None:
                    t["kappa_change"] = t["kappa"] - ref["kappa"]
        result["models"][m] = tasks
    # Pairs that flip for every model on a task: where rankings break whatever the model.
    envs = sorted({e for t in result["models"].values() for e in t})
    common = {}
    for e in envs:
        sets = [{(p["better_in_physics"], p["worse_in_physics"]) for p in t[e]["flipped_pairs"]}
                for t in result["models"].values() if e in t]
        common[e] = sorted(set.intersection(*sets)) if sets else []
    result["flipped_for_every_model"] = {e: [list(p) for p in v] for e, v in common.items()}
    return result


def _f(x, nd=3, signed=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    return f"{x:+.{nd}f}" if signed else f"{x:.{nd}f}"


def table(result: dict) -> list[str]:
    """A markdown table: one row per model and task."""
    lines = ["| World model | Task | Spearman | Change vs Push-T | Kappa | Change vs Push-T | Mean bias | "
             "Worst policy | Flipped pairs |", "|---|---|---|---|---|---|---|---|---|"]
    for m, tasks in result["models"].items():
        for e, t in tasks.items():
            lines.append(f"| {m} | {e} | {_f(t['spearman'])} | {_f(t.get('spearman_change'), signed=True)} | "
                         f"{_f(t.get('kappa'))} | {_f(t.get('kappa_change'), signed=True)} | "
                         f"{_f(t['mean_bias'], signed=True)} | {t['worst_policy']} ({t['bias'][t['worst_policy']]:+.3f}) | "
                         f"{len(t['flipped_pairs'])} |")
    return lines


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", nargs="+", type=Path, required=True, help="fidelity result JSONs (one per model and task)")
    p.add_argument("--reference-env", default=REFERENCE_ENV)
    p.add_argument("--out", type=Path, default=None, help="write the analysis JSON here")
    a = p.parse_args(argv)
    docs = []
    for f in a.results:
        d = json.loads(f.read_text())
        if label_from_path(f):
            d["_label"] = label_from_path(f)
        docs.append(d)
    res = analyse(docs, a.reference_env)
    print("\n".join(table(res)))
    for e, pairs in res["flipped_for_every_model"].items():
        if pairs:
            print(f"{e}: order flipped by every model: " + "; ".join(f"{x} > {y}" for x, y in pairs))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1))
        print(f"-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

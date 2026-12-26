# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Seed ensemble of Fidelity results: average the imagined scores of several training seeds of one world model.

Given result files of the same world-model architecture trained with different seeds, scored on the same pool, start
states, horizon and protocol, the script averages ``wm_final_coverage_per_seed`` per policy and start state and writes
a new result file whose summary metrics, core metrics and episode verdicts are recomputed with the same functions
``modo_sim.bench.verify`` uses. The physics side must be identical in every input (same policies, same
``gt_final_coverage_per_seed``); anything else is refused, because then the files did not score the same episodes.

    python scripts/ensemble_result.py A.json B.json C.json --label "WM v0 large, 3 seeds" --out ensemble.json

``modo-eval verify ensemble.json`` checks the output like any result file. The ensemble files of the headline
architecture are made with ``--headline`` (dev runs 79d, 79e, 83d; test runs 88b, 88c, 88d) into
``research/results/analysis/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "research" / "results"
MUST_MATCH = ("protocol", "seeds", "horizon", "env_id", "first_seed", "split")
TOL = 1e-12
HEADLINE = {
    "ensemble_wm_big_mix20_s012_mixed_80seeds_v02_dev.json": [
        "push_t/fidelity_wm_big_mix20_s0_mixed_80seeds_v02_kaggle_run79d.json",
        "push_t/fidelity_wm_big_mix20_s1_mixed_80seeds_v02_kaggle_run79e.json",
        "push_t/fidelity_wm_big_mix20_s2_mixed_80seeds_v02_kaggle_run83d.json"],
    "ensemble_wm_big_mix20_s012_mixed_80seeds_p10_test.json": [
        "push_t/fidelity_wm_big_mix20_s0_mixed_80seeds_p10_test_kaggle_run88b.json",
        "push_t/fidelity_wm_big_mix20_s1_mixed_80seeds_p10_test_kaggle_run88c.json",
        "push_t/fidelity_wm_big_mix20_s2_mixed_80seeds_p10_test_kaggle_run88d.json"],
}


def recompute(rows: list[dict]) -> dict:
    """Summary metrics, core metrics and verdicts of per-policy rows, as ``modo_sim.bench.verify`` computes them."""
    from modo_sim.bench.fidelity import SUCCESS_COVERAGE, physics_episode_equivalent_of_rows
    from modo_sim.bench.metrics import core_metrics, kendall_tau_b, mmrv, pairwise_agreement, pearson, spearman
    from modo_sim.bench.verdicts import verdicts_from_rows

    gt = [r["gt_final_coverage"] for r in rows]
    wm = [r["wm_final_coverage"] for r in rows]
    out = {"spearman": spearman(gt, wm), "pearson": pearson(gt, wm), "mean_abs_gap": float(np.abs(np.subtract(gt, wm)).mean()),
           "mmrv": mmrv(gt, wm), "kendall_tau_b": kendall_tau_b(gt, wm), "pairwise_agreement": pairwise_agreement(gt, wm),
           "pairwise_agreement_tol0.02": pairwise_agreement(gt, wm, 0.02), "core": core_metrics(rows)}
    v = verdicts_from_rows(rows, "gt_final_coverage_per_seed", "wm_final_coverage_per_seed", SUCCESS_COVERAGE)
    if v is not None:
        out["verdicts"] = v
    pee = physics_episode_equivalent_of_rows(rows)   # as fidelity.py records it, so the leaderboard can show it
    if pee is not None:
        out["core"]["physics_episode_equivalent"] = pee
    return out


def _git_commit() -> str:
    """The commit of the code that wrote the file, as ``fidelity.py`` records it."""
    from modo_sim.bench.fidelity import _git_commit as commit

    return commit()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ensemble(paths: list[str | Path], label: str | None = None) -> dict:
    """The seed-ensemble result of the given files. Raises ValueError if they did not score the same episodes."""
    from modo_sim.bench.fidelity import PROTOCOL_VERSION
    from modo_sim.bench.verify import check

    paths = [Path(p) for p in paths]
    if len(paths) < 2:
        raise ValueError("an ensemble needs at least two result files")
    docs = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    for p, d in zip(paths, docs):
        status, msgs = check(d)
        if status != "OK":
            raise ValueError(f"{p.name} does not verify ({status}): {'; '.join(msgs)}")
    ref, ref_path = docs[0], paths[0]
    for p, d in zip(paths[1:], docs[1:]):
        diff = [k for k in MUST_MATCH if d["summary"].get(k) != ref["summary"].get(k)]
        if diff:
            raise ValueError(f"{p.name} and {ref_path.name} differ in " + ", ".join(
                f"{k} ({d['summary'].get(k)!r} vs {ref['summary'].get(k)!r})" for k in diff))
        names, ref_names = [r["policy"] for r in d["policies"]], [r["policy"] for r in ref["policies"]]
        if names != ref_names:
            raise ValueError(f"{p.name} has a different policy pool than {ref_path.name}: {names} vs {ref_names}")
        for r, q in zip(d["policies"], ref["policies"]):
            g, h = np.asarray(r["gt_final_coverage_per_seed"]), np.asarray(q["gt_final_coverage_per_seed"])
            if g.shape != h.shape or np.max(np.abs(g - h)) > TOL:
                raise ValueError(f"{p.name}: the physics scores of {r['policy']} differ from {ref_path.name}, so the "
                                 "files did not score the same start states")
    rows = []
    for k, q in enumerate(ref["policies"]):
        w = np.mean([np.asarray(d["policies"][k]["wm_final_coverage_per_seed"], float) for d in docs], 0)
        rows.append({"policy": q["policy"], "gt_final_coverage": q["gt_final_coverage"],
                     "gt_final_coverage_per_seed": q["gt_final_coverage_per_seed"],
                     "wm_final_coverage": float(w.mean()), "wm_final_coverage_per_seed": [float(x) for x in w]})
    s0 = ref["summary"]
    proto = s0.get("protocol")
    summary = {"world_model": label or "seed ensemble of " + ", ".join(d["summary"].get("world_model", "?") for d in docs),
               "ensemble": "imagined final coverage averaged per policy and start state over the input files",
               "ensemble_of": [{"file": _rel(p), "sha256": _sha256(p), "world_model": d["summary"].get("world_model"),
                                "world_model_sha256": d["summary"].get("world_model_sha256")} for p, d in zip(paths, docs)],
               **{k: s0[k] for k in MUST_MATCH if k in s0},
               "n_policies": len(rows),
               "metrics_version": "v0.8.1: Spearman and Kendall tie-aware; MMRV tie rule as documented in mmrv()",
               **({"protocol_version": PROTOCOL_VERSION[proto]} if proto in PROTOCOL_VERSION else {}),
               **recompute(rows),
               "git_commit": _git_commit(),
               "command": "python scripts/ensemble_result.py " + " ".join(_rel(p) for p in paths)}
    return {"summary": summary, "policies": rows}


def _rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(RESULTS.resolve()).as_posix()
    except ValueError:
        return str(p)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--label", default=None, help="world-model name of the ensemble")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--headline", action="store_true",
                    help="write the headline architecture's dev and test ensembles into research/results/analysis/")
    a = ap.parse_args(argv)
    jobs = ([(RESULTS / "analysis" / name, [RESULTS / f for f in files],
              "World Model v0, GPU, large dynamics, random + 20% expert data, ensemble of 3 seeds")
             for name, files in HEADLINE.items()] if a.headline else [(a.out, a.files, a.label)])
    for out, files, label in jobs:
        if out is None:
            ap.error("give --out (or --headline)")
        res = ensemble(files, label)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
        s = res["summary"]
        v = s.get("verdicts") or {}
        k = v.get("kappa")
        print(f"{out.name}: Spearman {s['spearman']:.3f}  core {s['core'].get('spearman', float('nan')):.3f}  "
              f"MMRV {s['mmrv']:.4f}  kappa {'n/a' if k is None else f'{k:.3f}'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

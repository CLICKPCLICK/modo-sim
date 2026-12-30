# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""World-model checkpoint selection (issue #456): does a different training checkpoint change the conclusions?

Fidelity results are reported for one checkpoint per world model: the last one saved by its training run. If
rankings and verdicts change a lot between nearby checkpoints, that choice has to be fixed in the protocol. This
script scores several checkpoints of the same model and reports how much the conclusions move.

Two steps, either of which can be run alone:

1. ``--run``: score every checkpoint with ``modo-eval`` on one track. The checkpoint path is handed to the model
   through an environment variable (``--ckpt-env``, ``MODO_ENSEMBLE_CKPT`` by default). A checkpoint whose result
   file already exists is skipped, so an interrupted run resumes.
2. Analysis (always): for every result file, Spearman with physics over the policies' mean coverages and Cohen's
   kappa on the per-episode verdicts, each with a 95% bootstrap interval over start states (the same start-state
   resamples for every checkpoint, so the intervals are comparable). Across checkpoints: the range of each metric,
   whether that range is wider than the typical interval, and how similarly the checkpoints rank the policies
   (Spearman between their predicted mean coverages, lowest pair reported).

    # a small CPU model with checkpoints every 1,000 steps
    python training/train_ensemble_dynamics.py --data data/pusht_random --out runs/ens/ensemble.pt \\
        --steps 5000 --save-every 1000
    python benchmarks/checkpoint_selection.py --run --track quick-state \\
        --world-model modo_sim.bench.state_models:EnsembleStateWM \\
        --checkpoints runs/ens/ensemble_step1000.pt runs/ens/ensemble_step3000.pt runs/ens/ensemble.pt \\
        --results-dir runs/ckpt_sel --out runs/ckpt_sel/checkpoint_selection.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping, Sequence

import numpy as np

from modo_sim.bench import metrics as M
from modo_sim.bench.verdicts import verdict_agreement


def _per_seed(rows: Sequence[Mapping[str, Any]], key: str) -> np.ndarray:
    return np.array([np.asarray(r[key], float) for r in rows])       # (policies, start states)


def load_result(path: str | Path) -> dict:
    d = json.loads(Path(path).read_text())
    rows = d["policies"]
    if not isinstance(rows, list) or not rows or "gt_final_coverage_per_seed" not in rows[0]:
        raise ValueError(f"{path}: not a Fidelity result with per-start-state coverages")
    return {"policies": [r["policy"] for r in rows], "gt": _per_seed(rows, "gt_final_coverage_per_seed"),
            "wm": _per_seed(rows, "wm_final_coverage_per_seed"), "summary": d.get("summary", {})}


def _metrics(gt: np.ndarray, wm: np.ndarray, threshold: float) -> tuple[float, float]:
    rho = M.spearman(gt.mean(1), wm.mean(1))
    kappa = verdict_agreement((gt >= threshold).ravel(), (wm >= threshold).ravel())["kappa"]
    return float(rho), float("nan") if kappa is None else float(kappa)


def analyse(results: Mapping[str, Mapping[str, Any]], threshold: float = 0.95, resamples: int = 1000,
            seed: int = 0) -> dict:
    """Per-checkpoint metrics with start-state intervals, and their spread across checkpoints."""
    labels = list(results)
    if len(labels) < 2:
        raise ValueError("need at least two checkpoints")
    first = results[labels[0]]
    for lab in labels[1:]:
        r = results[lab]
        if r["policies"] != first["policies"] or r["gt"].shape != first["gt"].shape:
            raise ValueError(f"{lab}: another policy pool or number of start states than {labels[0]}")
        if not np.allclose(r["gt"], first["gt"]):
            raise ValueError(f"{lab}: physics differs from {labels[0]}; checkpoints must share the same track run")
    n = first["gt"].shape[1]
    idx = np.random.default_rng(seed).integers(0, n, size=(resamples, n))
    per: dict[str, dict] = {}
    for lab in labels:
        gt, wm = results[lab]["gt"], results[lab]["wm"]
        rho, kap = _metrics(gt, wm, threshold)
        boot = np.array([_metrics(gt[:, b], wm[:, b], threshold) for b in idx])
        ci = {name: [float(np.nanpercentile(boot[:, j], 2.5)), float(np.nanpercentile(boot[:, j], 97.5))]
              for j, name in enumerate(("spearman", "kappa"))}
        per[lab] = {"spearman": rho, "kappa": kap, "ci95": ci}
    spread = {}
    for m in ("spearman", "kappa"):
        vals = np.array([per[lab][m] for lab in labels])
        widths = np.array([per[lab]["ci95"][m][1] - per[lab]["ci95"][m][0] for lab in labels])
        rng = float(np.nanmax(vals) - np.nanmin(vals))
        spread[m] = {"min": float(np.nanmin(vals)), "max": float(np.nanmax(vals)), "range": rng,
                     "median_ci_width": float(np.nanmedian(widths)),
                     "range_exceeds_ci": bool(rng > np.nanmedian(widths))}
    means = {lab: results[lab]["wm"].mean(1) for lab in labels}
    pairs = [(a, b, float(M.spearman(means[a], means[b]))) for i, a in enumerate(labels) for b in labels[i + 1:]]
    low = min(pairs, key=lambda p: p[2])
    return {"checkpoints": labels, "policies": first["policies"], "start_states": n, "threshold": threshold,
            "bootstrap": {"resamples": resamples, "seed": seed, "level": 0.95, "over": "start states"},
            "per_checkpoint": per, "spread": spread,
            "between_checkpoints": {"lowest_ranking_agreement": {"a": low[0], "b": low[1], "spearman": low[2]},
                                    "pairs": [{"a": a, "b": b, "spearman": s} for a, b, s in pairs]}}


def run_checkpoints(checkpoints: Sequence[str], world_model: str, track: str, results_dir: Path,
                    ckpt_env: str = "MODO_ENSEMBLE_CKPT", seeds: int | None = None,
                    extra: Sequence[str] = ()) -> dict[str, Path]:
    """Score every checkpoint with modo-eval; skip those whose result file exists (resume)."""
    results_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    for ck in checkpoints:
        lab = Path(ck).stem
        if lab in out:
            raise ValueError(f"two checkpoints share the label {lab}")
        res = results_dir / f"{lab}.json"
        out[lab] = res
        if res.exists():
            print(f"{lab}: {res} exists, skipped")
            continue
        cmd = [sys.executable, "-m", "modo_sim.cli", "--world-model", world_model, "--track", track,
               "--out", str(res), *extra]
        if seeds is not None:
            cmd += ["--seeds", str(seeds)]
        print(f"{lab}: {' '.join(cmd)}")
        subprocess.run(cmd, check=True, env={**os.environ, ckpt_env: str(ck)})
    return out


def _clean(x: Any) -> Any:
    if isinstance(x, float):
        return None if not np.isfinite(x) else round(x, 4)
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return x


def report_lines(a: Mapping[str, Any]) -> list[str]:
    lines = [f"{'checkpoint':28s} {'Spearman':>22s} {'kappa':>22s}"]
    for lab in a["checkpoints"]:
        p = a["per_checkpoint"][lab]
        s, k = p["ci95"]["spearman"], p["ci95"]["kappa"]
        lines.append(f"{lab:28s} {p['spearman']:6.3f} [{s[0]:.3f}, {s[1]:.3f}] {p['kappa']:6.3f} [{k[0]:.3f}, {k[1]:.3f}]")
    for m, sp in a["spread"].items():
        more = "wider than" if sp["range_exceeds_ci"] else "within"
        lines.append(f"{m}: range {sp['range']:.3f} across checkpoints, {more} the median 95% interval "
                     f"({sp['median_ci_width']:.3f})")
    lo = a["between_checkpoints"]["lowest_ranking_agreement"]
    lines.append(f"lowest ranking agreement between two checkpoints: {lo['a']} vs {lo['b']}, Spearman {lo['spearman']:.3f}")
    return lines


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", nargs="*", default=[],
                   help="Fidelity result files of the checkpoints, as LABEL=PATH or PATH (label = file name)")
    p.add_argument("--run", action="store_true", help="score --checkpoints with modo-eval first")
    p.add_argument("--checkpoints", nargs="*", default=[])
    p.add_argument("--world-model", default="modo_sim.bench.state_models:EnsembleStateWM")
    p.add_argument("--track", default="quick-state")
    p.add_argument("--seeds", type=int, default=None)
    p.add_argument("--ckpt-env", default="MODO_ENSEMBLE_CKPT")
    p.add_argument("--results-dir", type=Path, default=Path("runs/checkpoint_selection"))
    p.add_argument("--threshold", type=float, default=0.95)
    p.add_argument("--resamples", type=int, default=1000)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    files: dict[str, Path] = {}
    if a.run:
        if len(a.checkpoints) < 2:
            p.error("--run needs at least two --checkpoints")
        files.update(run_checkpoints(a.checkpoints, a.world_model, a.track, a.results_dir, a.ckpt_env, a.seeds))
    for item in a.results:
        lab, _, path = item.rpartition("=")
        files[lab or Path(path).stem] = Path(path)
    if len(files) < 2:
        p.error("give at least two result files (--results) or two checkpoints with --run")
    res = analyse({lab: load_result(f) for lab, f in files.items()}, a.threshold, a.resamples)
    res["files"] = {lab: str(f) for lab, f in files.items()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(_clean(res), indent=1, allow_nan=False) + "\n")
    print("\n".join(report_lines(res)))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

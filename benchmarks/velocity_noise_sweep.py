# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Velocity-noise sweep: how the physics oracle's ranking and verdicts change with the size of the velocity noise.

The physics oracle simulates the world exactly; only the velocity its policies are given differs. With
``oracle-true-velocity`` they get the simulator's velocities (noise scale 0), with
``oracle-noisy-velocity:SCALE`` the true velocities plus white noise of SCALE times the finite-difference
error (``modo_sim/bench/fd_velocity_error.json``), and with ``oracle`` the finite-difference velocities
themselves, whose error has the same size as SCALE 1 but lags the truth. This script reads such result files
(same pool, same start states) and reports, for each noise scale, Spearman, core Spearman (without
``random`` and ``hold``), kappa and the false-fail and false-pass rates, with 95% start-state cluster
bootstrap intervals: start states are drawn with replacement and every policy's episode on a drawn start
state stays with it (``modo_sim.bench.verdicts.verdict_intervals`` for the verdict metrics, the same draws
for core Spearman). The finite-difference oracle is reported next to the curve as a reference. No rollouts
are run.

    python benchmarks/velocity_noise_sweep.py --noisy RUN_x0.5.json RUN_x1.json RUN_x2.json --out sweep.json

The noise scale of each ``--noisy`` file is read from its world-model name
(``oracle_physics_noisy_velocity`` is 1, ``oracle_physics_noisy_velocity_x0.5`` is 0.5); ``0.5=FILE`` sets
it explicitly. ``--true`` and ``--fd`` default to runs 79a and 79b.

Output JSON::

    {"description", "resamples", "seed", "n_policies", "n_start_states", "policies",
     "points": [{"scale", "file", "world_model", "spearman", "core_spearman", "core_spearman_ci95", "kappa",
                 "kappa_ci95", "false_fail_rate", "false_fail_rate_ci95", "false_pass_rate",
                 "false_pass_rate_ci95", "physics_episodes_differing"}, ...],   # sorted by scale
     "finite_difference": {same fields, "scale": null} | null}
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modo_sim.bench.metrics import SUCCESS_COVERAGE, TRIVIAL_POLICIES, spearman  # noqa: E402
from modo_sim.bench.verdicts import verdict_agreement, verdict_intervals  # noqa: E402

R = ROOT / "research" / "results" / "push_t"
TRUE_FILE = R / "fidelity_oracle_true_velocity_mixed_80seeds_v02_kaggle_run79a.json"
FD_FILE = R / "fidelity_oracle_mixed_80seeds_v02_kaggle_run79b.json"
GT, WM = "gt_final_coverage_per_seed", "wm_final_coverage_per_seed"
_NOISY = re.compile(r"^oracle_physics_noisy_velocity(?:_x(?P<scale>[0-9.eE+-]+))?$")


def scale_of(world_model: str) -> float | None:
    """Noise scale from a result file's world-model name; None for the finite-difference oracle."""
    if world_model == "oracle_physics_true_velocity":
        return 0.0
    if world_model == "oracle_physics":
        return None
    m = _NOISY.match(world_model)
    if not m:
        raise ValueError(f"{world_model!r} is not a physics oracle with true, noisy or finite-difference velocities")
    return float(m.group("scale")) if m.group("scale") else 1.0


def _load(path: Path) -> tuple[dict, list[dict]]:
    d = json.loads(Path(path).read_text())
    rows = d["policies"]
    if any(GT not in r or WM not in r for r in rows):
        raise ValueError(f"{path} has no per-start-state coverages ({GT}, {WM})")
    return d["summary"], rows


def _ci(lst: list[float], level: float = 0.95) -> list[float] | None:
    if not lst:
        return None
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    return [float(np.percentile(lst, lo)), float(np.percentile(lst, hi))]


def point(rows: list[dict], resamples: int = 1000, seed: int = 0) -> dict:
    """Ranking and verdict metrics of one result file, with start-state cluster bootstrap intervals."""
    g = np.stack([np.asarray(r[GT], float) for r in rows])     # (policies, start states)
    w = np.stack([np.asarray(r[WM], float) for r in rows])
    G, W = g >= SUCCESS_COVERAGE, w >= SUCCESS_COVERAGE
    core = np.array([r["policy"] not in TRIVIAL_POLICIES for r in rows])
    v = verdict_agreement(G.ravel(), W.ravel())
    ci = verdict_intervals(list(G), list(W), n_boot=resamples, seed=seed) or {}
    n = g.shape[1]
    rng = np.random.default_rng(seed)
    core_boot: list[float] = []
    for _ in range(resamples):
        idx = rng.integers(0, n, n)
        s = spearman(g[core][:, idx].mean(1), w[core][:, idx].mean(1))
        if np.isfinite(s):
            core_boot.append(s)
    gm, wm = g.mean(1), w.mean(1)
    return {"spearman": spearman(gm, wm), "core_spearman": spearman(gm[core], wm[core]),
            "core_spearman_ci95": _ci(core_boot),
            "kappa": v["kappa"], "kappa_ci95": ci.get("kappa"),
            "false_fail_rate": v["false_fail_rate"], "false_fail_rate_ci95": ci.get("false_fail_rate"),
            "false_pass_rate": v["false_pass_rate"], "false_pass_rate_ci95": ci.get("false_pass_rate"),
            "n_dropped": {**(ci.get("n_dropped") or {}), "core_spearman": resamples - len(core_boot)}}


def sweep(files: list[tuple[float | None, Path]], resamples: int = 1000, seed: int = 0) -> dict:
    """``files``: (noise scale or None for finite differences, path). All must share pool and start states."""
    if not files:
        raise ValueError("no result files")
    loaded = [(sc, Path(p), *_load(Path(p))) for sc, p in files]
    names = [r["policy"] for r in loaded[0][3]]
    ref = np.stack([np.asarray(r[GT], float) for r in loaded[0][3]])
    points, fd = [], None
    for sc, p, summary, rows in loaded:
        if [r["policy"] for r in rows] != names:
            raise ValueError(f"{p} has a different policy pool from {loaded[0][1]}")
        g = np.stack([np.asarray(r[GT], float) for r in rows])
        if g.shape != ref.shape:
            raise ValueError(f"{p} covers {g.shape[1]} start states, {loaded[0][1]} covers {ref.shape[1]}")
        entry = {"scale": sc, "file": p.name, "world_model": summary.get("world_model"),
                 **point(rows, resamples, seed),
                 # physics does not depend on the velocity channel, but Diffusion Policy sampling can differ
                 # between code or library versions; count the episodes that do
                 "physics_episodes_differing": int((np.abs(g - ref) > 1e-9).sum())}
        if sc is None:
            if fd is not None:
                raise ValueError("more than one finite-difference file")
            fd = entry
        else:
            points.append(entry)
    scales = [e["scale"] for e in points]
    if len(set(scales)) != len(scales):
        raise ValueError(f"repeated noise scale in {scales}")
    points.sort(key=lambda e: e["scale"])
    return {"description": "Physics oracle with the policies given true velocities plus white noise of SCALE "
                           "times the finite-difference error (scale 0: true velocities), and the "
                           "finite-difference oracle as a reference. Intervals: start-state cluster bootstrap, "
                           f"{resamples} resamples, seed {seed}; the same draws for every metric of a file. "
                           "physics_episodes_differing counts physics episodes that differ from the first file "
                           "read (Diffusion Policy sampling under other code or library versions).",
            "resamples": resamples, "seed": seed, "n_policies": len(names), "n_start_states": int(ref.shape[1]),
            "policies": names, "points": points, "finite_difference": fd}


def _noisy_arg(s: str) -> tuple[float | None, Path]:
    if "=" in s:
        given, name = s.split("=", 1)
        return float(given), Path(name)
    path = Path(s)
    scale = scale_of(_load(path)[0].get("world_model", ""))
    if scale is None:
        raise ValueError(f"{path} is the finite-difference oracle; pass it with --fd")
    return scale, path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--noisy", nargs="+", required=True, help="oracle-noisy-velocity result files (or SCALE=FILE)")
    ap.add_argument("--true", type=Path, default=TRUE_FILE, help="true-velocity oracle (noise scale 0); default run 79a")
    ap.add_argument("--fd", type=Path, default=FD_FILE, help="finite-difference oracle; default run 79b")
    ap.add_argument("--no-fd", action="store_true", help="leave the finite-difference reference out")
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    files: list[tuple[float | None, Path]] = [(0.0, a.true)] + [_noisy_arg(s) for s in a.noisy]
    if not a.no_fd:
        files.append((None, a.fd))
    out = sweep(files, a.resamples, a.seed)

    def fmt(x, ci):
        return "n/a" if x is None else f"{x:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")

    for e in out["points"] + ([out["finite_difference"]] if out["finite_difference"] else []):
        label = "finite diff." if e["scale"] is None else f"scale {e['scale']:g}"
        print(f"{label:13s} kappa {fmt(e['kappa'], e['kappa_ci95'])}  false fail "
              f"{fmt(e['false_fail_rate'], e['false_fail_rate_ci95'])}  core Spearman "
              f"{fmt(e['core_spearman'], e['core_spearman_ci95'])}")
    if a.out:
        a.out.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

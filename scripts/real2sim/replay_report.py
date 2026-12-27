# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Report on real Push-T episodes against their MuJoCo replay, from the JSONL of ``replay_episodes.py``.

    python scripts/real2sim/replay_report.py real_replay.jsonl --out replay_report.json --plot replay_scatter.png

It reports, over the replayed episodes (the JSONL's per-episode rows; its summary line is ignored):

* Spearman of real vs replayed final coverage, with a bootstrap 95% interval over episodes;
* success agreement and Cohen's kappa (``real_success`` vs ``sim_success``), each with a bootstrap interval;
* quantiles (10, 25, 50, 75, 90 %) of the final block position error (cm) and yaw error (degrees);
* a scatter plot of real vs replayed final coverage (written with the Agg backend, no display needed).

Bootstrap resamples with an undefined value (a constant side for Spearman, every verdict the same for kappa) are
left out of that interval, and the number kept is reported.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

QUANTILES = (10, 25, 50, 75, 90)
_REQUIRED_FIELDS = (
    "real_final_coverage",
    "sim_final_coverage",
    "real_success",
    "sim_success",
    "final_position_error_cm",
    "final_yaw_error_deg",
)
_COVERAGE_FIELDS = ("real_final_coverage", "sim_final_coverage")
_ERROR_FIELDS = ("final_position_error_cm", "final_yaw_error_deg")


def load_rows(path: str | Path) -> list[dict]:
    """Per-episode rows of a ``replay_episodes.py`` JSONL (the summary line is skipped)."""
    rows = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), start=1):
        if line.strip():
            try:
                r = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(r, dict):
                raise ValueError(f"line {line_number}: expected a JSON object")
            if "summary" not in r:
                missing = [key for key in _REQUIRED_FIELDS if key not in r]
                if missing:
                    raise ValueError(f"line {line_number}: missing required fields: {', '.join(missing)}")
                for key in ("real_success", "sim_success"):
                    if not isinstance(r[key], bool):
                        raise ValueError(f"line {line_number}: {key} must be a boolean")
                for key in _COVERAGE_FIELDS + _ERROR_FIELDS:
                    value = r[key]
                    try:
                        finite = not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)
                    except OverflowError:
                        finite = False
                    if not finite:
                        raise ValueError(f"line {line_number}: {key} must be a finite number")
                for key in _COVERAGE_FIELDS:
                    if not 0 <= r[key] <= 1:
                        raise ValueError(f"line {line_number}: {key} must be between 0 and 1")
                for key in _ERROR_FIELDS:
                    if r[key] < 0:
                        raise ValueError(f"line {line_number}: {key} must not be negative")
                rows.append(r)
    if not rows:
        raise ValueError(f"{path} holds no replayed episodes")
    return rows


def _none_if_nan(x) -> float | None:
    return None if x is None or not np.isfinite(x) else float(x)


def _interval(values: list[float]) -> dict:
    v = np.array([x for x in values if x is not None and np.isfinite(x)], float)
    if not len(v):
        return {"low": None, "high": None, "n_kept": 0}
    return {"low": float(np.percentile(v, 2.5)), "high": float(np.percentile(v, 97.5)), "n_kept": int(len(v))}


def report(rows: list[dict], n_boot: int = 1000, seed: int = 0) -> dict:
    """The agreement report as a dict (fractions in [0, 1], errors in cm and degrees)."""
    from modo_sim.bench.metrics import spearman
    from modo_sim.bench.verdicts import verdict_agreement

    real = np.array([r["real_final_coverage"] for r in rows], float)
    sim = np.array([r["sim_final_coverage"] for r in rows], float)
    rs = np.array([bool(r["real_success"]) for r in rows])
    ss = np.array([bool(r["sim_success"]) for r in rows])
    pos = np.array([r["final_position_error_cm"] for r in rows], float)
    yaw = np.array([r["final_yaw_error_deg"] for r in rows], float)
    n = len(rows)
    v = verdict_agreement(rs, ss)
    rng = np.random.default_rng(seed)
    b_rho, b_agree, b_kappa = [], [], []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        b_rho.append(spearman(real[i], sim[i]))
        bv = verdict_agreement(rs[i], ss[i])
        b_agree.append(bv["agreement"])
        b_kappa.append(bv["kappa"])
    return {
        "episodes": n,
        "spearman_final_coverage": {"value": _none_if_nan(spearman(real, sim)), "ci95": _interval(b_rho)},
        "success_agreement": {"value": v["agreement"], "ci95": _interval(b_agree)},
        "success_kappa": {"value": v["kappa"], "ci95": _interval(b_kappa)},
        "success_counts": {k: v[k] for k in ("both_pass", "both_fail", "false_pass", "false_fail")},
        "real_success_rate": v["gt_pass_rate"], "sim_success_rate": v["wm_pass_rate"],
        "final_position_error_cm": {f"q{q}": float(np.percentile(pos, q)) for q in QUANTILES},
        "final_yaw_error_deg": {f"q{q}": float(np.percentile(yaw, q)) for q in QUANTILES},
        "bootstrap": {"resamples": n_boot, "seed": seed, "over": "episodes"},
        "definitions": "real = the real episode's final coverage and success; sim = the same episode replayed in "
                       "MuJoCo from its pusher path (scripts/real2sim/replay_episodes.py)",
    }


def scatter(rows: list[dict], path: str | Path) -> Path:
    """Real vs replayed final coverage, one point per episode, saved with the Agg backend."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    real = [r["real_final_coverage"] for r in rows]
    sim = [r["sim_final_coverage"] for r in rows]
    fig, ax = plt.subplots(figsize=(4.2, 4.2), dpi=150)
    ax.plot([0, 1], [0, 1], color="0.75", lw=1, zorder=0)
    ax.scatter(real, sim, s=14, color="#2a6f97", alpha=0.8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Real final coverage")
    ax.set_ylabel("Replayed final coverage (MuJoCo)")
    ax.set_title(f"Real vs replayed Push-T episodes (n = {len(rows)})", fontsize=9)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def summary_lines(rep: dict) -> list[str]:
    def ci(m):
        c = m["ci95"]
        return "n/a" if c["low"] is None else f"[{c['low']:.2f}, {c['high']:.2f}]"

    def val(x):
        return "undefined" if x is None else f"{x:.3f}"

    p, y = rep["final_position_error_cm"], rep["final_yaw_error_deg"]
    return [f"{rep['episodes']} episodes",
            f"Spearman of final coverage {val(rep['spearman_final_coverage']['value'])} "
            f"(95% {ci(rep['spearman_final_coverage'])})",
            f"Success agreement {val(rep['success_agreement']['value'])} (95% {ci(rep['success_agreement'])}), "
            f"kappa {val(rep['success_kappa']['value'])} (95% {ci(rep['success_kappa'])})",
            f"Final position error cm: median {p['q50']:.2f}, 10-90% {p['q10']:.2f} to {p['q90']:.2f}",
            f"Final yaw error deg: median {y['q50']:.1f}, 10-90% {y['q10']:.1f} to {y['q90']:.1f}"]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("jsonl", type=Path, help="output of scripts/real2sim/replay_episodes.py")
    p.add_argument("--out", type=Path, default=Path("replay_report.json"))
    p.add_argument("--plot", type=Path, default=Path("replay_scatter.png"))
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    try:
        rows = load_rows(a.jsonl)
        rep = report(rows, a.bootstrap, a.seed)
        rep["source"] = str(a.jsonl)
        a.out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
        scatter(rows, a.plot)
    except (OSError, UnicodeError, ValueError) as exc:
        print(f"replay-report: {exc}", file=sys.stderr)
        return 2
    print("\n".join(summary_lines(rep)))
    print(f"-> {a.out}, {a.plot}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

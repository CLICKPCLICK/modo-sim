# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Compare Fidelity result files of the same run made on different platforms (Linux, macOS, Windows).

    python scripts/compare_platform_summaries.py linux.json macos.json windows.json
    python scripts/compare_platform_summaries.py --run physics_linux.json [--seeds 3 --horizon 100]

``--run`` writes a physics-only summary (scripted planner at noise 0, 0.25 and 0.5, random, hold, and with ``--kit``
the quick track's Diffusion Policy checkpoints from the Fidelity Kit when they can be downloaded and loaded) on the
first dev start states, with state observations only. CI runners for macOS and Windows have no
OpenGL, so this mode does not render frames. Physics is the only part of the benchmark that differs between
platforms, so it is what has to agree. The file has the result-file layout with ``gt_*`` fields only.

MuJoCo results differ in the last digits between platforms, and after many contact steps such a difference
can flip an episode. This script checks whether that reaches the benchmark's conclusions. Every file must
score the same policies on the same start states. The first file is the reference. The check fails when:

* two policies more than ``--tol`` apart in one file (default 0.02 final coverage, the leaderboard's
  pairwise-agreement tolerance) are in the opposite order in another file, for physics (``gt``) or for the
  world model (``wm``);
* Spearman or MMRV differs from the reference by more than ``--metric-tol`` (default 0.05).

Per-policy coverage differences and the episode verdict counts are printed for information only. Exit code 0
when the files agree, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

VERDICT_COUNTS = ("both_pass", "both_fail", "false_pass", "false_fail")


RUN_POLICIES = (("expert", 0.0), ("expert", 0.25), ("expert", 0.5), ("random",), ("hold",))


def kit_policies() -> list[tuple]:
    """The quick track's Diffusion Policy checkpoints from the Fidelity Kit, or [] if they cannot be had."""
    try:
        from huggingface_hub import snapshot_download

        from modo_sim.cli import KIT_REPO, TRACKS

        steps = TRACKS["quick"]["steps"]
        root = Path(snapshot_download(KIT_REPO, allow_patterns=[f"policies/dp_pusht_state_step{s}.pt" for s in steps]))
        return [("dp", str(root / "policies" / f"dp_pusht_state_step{s}.pt")) for s in steps]
    except Exception as e:  # noqa: BLE001  no network, no extras: compare the scripted policies only
        print(f"kit policies skipped: {type(e).__name__}: {e}", file=sys.stderr)
        return []


def physics_summary(seeds: int = 3, horizon: int = 100, first_seed: int | None = None, kit: bool = False) -> dict:
    """Final physics coverage of each policy, with state observations (no rendering)."""
    import gymnasium as gym
    import mujoco
    import numpy as np

    import modo_sim  # noqa: F401  registers the environments
    from modo_sim.bench.policies import make_policy, to_delta
    from modo_sim.bench.protocol import reset_policy
    from modo_sim.bench.splits import DEV_FIRST_SEED
    from modo_sim.physics.mujoco_backend import MujocoBackend

    first = DEV_FIRST_SEED if first_seed is None else first_seed
    backend = MujocoBackend()
    rows = []
    specs = list(RUN_POLICIES)
    if kit:
        specs = [*kit_policies(), *specs]
    for spec in specs:
        try:
            pol = make_policy(spec)
        except Exception as e:  # noqa: BLE001  a checkpoint that does not load is left out, not fatal
            print(f"{spec}: skipped ({type(e).__name__}: {e})", file=sys.stderr)
            continue
        name = (f"expert_eps{spec[1]:g}" if spec[0] == "expert"
                else Path(spec[1]).stem if spec[0] == "dp" else spec[0])
        finals = []
        for seed in range(first, first + seeds):
            env = gym.make("ModoPushT-v0", obs_mode="state", action_mode="delta").unwrapped
            obs, info = env.reset(seed=seed)
            reset_policy(pol, seed)
            states = [obs["state"] if isinstance(obs, dict) else obs]
            for _ in range(horizon):
                d = to_delta(pol(states), states[-1][:2], backend)
                obs, _, _, _, info = env.step(d)
                states.append(obs["state"] if isinstance(obs, dict) else obs)
            env.close()
            finals.append(float(info["coverage"]))
        rows.append({"policy": name, "gt_final_coverage": float(np.mean(finals)), "gt_final_coverage_per_seed": finals})
    return {"summary": {"kind": "physics_only", "env_id": "ModoPushT-v0", "seeds": seeds, "first_seed": first,
                        "horizon": horizon, "mujoco_version": mujoco.__version__, "platform": sys.platform},
            "policies": rows}


def order_flips(ref: dict[str, float], other: dict[str, float], tol: float) -> list[tuple[str, str]]:
    """Pairs (a, b) with a better than b by more than ``tol`` in one file and worse by more than ``tol`` in the
    other. A pair only counts when it is clearly ordered in both files, so near-ties never fail the check."""
    names = sorted(ref)
    return [(a, b) for a in names for b in names
            if ref[a] - ref[b] > tol and other[b] - other[a] > tol]


def _num(v) -> float:
    return math.nan if v is None else float(v)


def compare(results: list[dict], labels: list[str], tol: float = 0.02, metric_tol: float = 0.05) -> tuple[list[str], list[str]]:
    """``(problems, report_lines)`` for result dicts of the same run on different platforms."""
    problems, lines = [], []
    rows = [{r["policy"]: r for r in d["policies"]} for d in results]
    ref_names = set(rows[0])
    for lab, rw, d in zip(labels[1:], rows[1:], results[1:]):
        if set(rw) != ref_names:
            problems.append(f"{lab}: policies differ from {labels[0]} ({sorted(set(rw) ^ ref_names)})")
        if d["summary"].get("seeds") != results[0]["summary"].get("seeds") or \
                d["summary"].get("first_seed") != results[0]["summary"].get("first_seed"):
            problems.append(f"{lab}: start states differ from {labels[0]}")
    if problems:
        return problems, lines
    names = sorted(ref_names)
    sides = [side for side in ("gt", "wm")
             if all(f"{side}_final_coverage" in rw[n] for rw in rows for n in names)]
    for side in sides:
        key = f"{side}_final_coverage"
        ref = {n: rows[0][n][key] for n in names}
        for lab, rw in zip(labels[1:], rows[1:]):
            other = {n: rw[n][key] for n in names}
            flips = order_flips(ref, other, tol) + [(b, a) for a, b in order_flips(other, ref, tol)]
            for a, b in sorted(set(flips)):
                problems.append(f"{lab}: {side} order of {a} and {b} is the opposite of {labels[0]} "
                                f"({ref[a]:.3f} vs {ref[b]:.3f} there, {other[a]:.3f} vs {other[b]:.3f} here)")
            worst = max(names, key=lambda n: abs(other[n] - ref[n]))
            lines.append(f"{lab:10s} {side} largest coverage difference from {labels[0]}: "
                         f"{abs(other[worst] - ref[worst]):.4f} ({worst})")
    for metric in ("spearman", "mmrv"):
        if metric not in results[0]["summary"]:
            continue
        r0 = _num(results[0]["summary"].get(metric))
        for lab, d in zip(labels[1:], results[1:]):
            v = _num(d["summary"].get(metric))
            if math.isnan(r0) != math.isnan(v) or (not math.isnan(r0) and abs(v - r0) > metric_tol):
                problems.append(f"{lab}: {metric} {v:.4f} differs from {labels[0]}'s {r0:.4f} by more than {metric_tol}")
    gt_pass = [sum(x >= 0.95 for n in names for x in rw[n].get("gt_final_coverage_per_seed", [])) for rw in rows]
    if len(set(gt_pass)) > 1:
        lines.append(f"physics passes differ between platforms: {dict(zip(labels, gt_pass))}")
    lines.append(f"{'platform':10s} {'spearman':>9s} {'mmrv':>7s}  " + " ".join(f"{k:>10s}" for k in VERDICT_COUNTS)
                 + f" {'gt_passes':>10s}")
    for lab, d, gp in zip(labels, results, gt_pass):
        s, v = d["summary"], d["summary"].get("verdicts") or {}
        lines.append(f"{lab:10s} {_num(s.get('spearman')):9.4f} {_num(s.get('mmrv')):7.4f}  "
                     + " ".join(f"{v.get(k, '-')!s:>10s}" for k in VERDICT_COUNTS) + f" {gp:>10d}")
    return problems, lines


def main(argv: list[str] | None = None) -> int:
    """Command line entry point; returns the exit code."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="\n".join(__doc__.splitlines()[2:]))
    p.add_argument("results", nargs="*", type=Path, help="Result JSON files; the first is the reference.")
    p.add_argument("--run", type=Path, default=None, help="Write a physics-only summary to this file and exit.")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--horizon", type=int, default=100)
    p.add_argument("--kit", action="store_true", help="With --run: also the kit's Diffusion Policies, if they load.")
    p.add_argument("--labels", nargs="*", default=None, help="A name per file (default: the file names).")
    p.add_argument("--tol", type=float, default=0.02)
    p.add_argument("--metric-tol", type=float, default=0.05)
    a = p.parse_args(argv)
    if a.run:
        a.run.write_text(json.dumps(physics_summary(a.seeds, a.horizon, kit=a.kit), indent=1))
        print(f"wrote {a.run}")
        return 0
    if len(a.results) < 2:
        p.error("need at least two result files")
    labels = a.labels or [f.stem for f in a.results]
    if len(labels) != len(a.results):
        p.error("one label per file")
    results = [json.loads(f.read_text(encoding="utf-8")) for f in a.results]
    problems, lines = compare(results, labels, a.tol, a.metric_tol)
    print("\n".join(lines))
    for m in problems:
        print("MISMATCH", m)
    print("AGREE" if not problems else f"DISAGREE ({len(problems)} problems)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

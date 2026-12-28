"""Episode verdict agreement for saved Fidelity result files.

Reads result JSONs that keep per-start-state values and prints, for each, how often the world model gives the
same pass/fail verdict as physics on single episodes (see ``modo_sim.bench.verdicts``). Older files without
per-seed values are listed as skipped. Nothing in the result files is changed.

Results with step-level values (issue #473) also get ``step_level``: the mean absolute per-step coverage error and
the rank agreement of steps to success between model and physics (``modo_sim.bench.verdicts.step_level``); the
printed table shows them as ``step`` and ``tts``.

    python benchmarks/verdict_report.py research/results/push_t/*.json --out verdicts.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from modo_sim.bench.fidelity import SUCCESS_COVERAGE
from modo_sim.bench.verdicts import step_level, verdicts_from_rows


def report(path: Path) -> dict | None:
    data = json.loads(path.read_text())
    if not isinstance(data, dict):  # analysis files with another layout
        return None
    rows = data.get("policies", [])
    s = data.get("summary", {})
    if rows and "gt_success_per_seed" in rows[0]:  # pick-and-place: success is already a verdict
        v = verdicts_from_rows(rows, "gt_success_per_seed", "wm_success_per_seed")
    else:
        v = verdicts_from_rows(rows, "gt_final_coverage_per_seed", "wm_final_coverage_per_seed", SUCCESS_COVERAGE)
    if v is None:
        return None
    out = {"file": str(path), "world_model": s.get("world_model"), "protocol": s.get("protocol"),
           "spearman": s.get("spearman"), "verdicts": v}
    st = step_level(rows)
    if st is not None:
        out["step_level"] = st
    return out


def _fmt(x, spec=".2f"):
    return "  n/a" if x is None else format(x, spec)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=None, help="Write all reports to this JSON file.")
    a = p.parse_args(argv)
    out, skipped = [], []
    print(f"{'file':62s} {'rho':>5s} {'agree':>5s} {'chance':>6s} {'kappa':>5s} {'FP':>5s} {'FF':>5s} {'bias':>6s} "
          f"{'step':>5s} {'tts':>5s}")
    for f in sorted(a.files):
        r = report(f)
        if r is None:
            skipped.append(f.name)
            continue
        out.append(r)
        v = r["verdicts"]
        print(f"{f.name[:62]:62s} {_fmt(r['spearman']):>5s} {_fmt(v['agreement']):>5s} {_fmt(v['chance_agreement']):>6s} "
              f"{_fmt(v['kappa']):>5s} {_fmt(v['false_pass_rate']):>5s} {_fmt(v['false_fail_rate']):>5s} "
              f"{_fmt(v['pass_rate_bias'], '+.2f'):>6s} "
              f"{_fmt(r.get('step_level', {}).get('step_coverage_abs_error'), '.3f'):>5s} "
              f"{_fmt(r.get('step_level', {}).get('steps_to_success', {}).get('spearman_episodes')):>5s}")
    if skipped:
        print(f"skipped (no per-seed values): {len(skipped)} files")
    if a.out:
        a.out.write_text(json.dumps(out, indent=1))
        print(f"-> {a.out}")


if __name__ == "__main__":
    main()

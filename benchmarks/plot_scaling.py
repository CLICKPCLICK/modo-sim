# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Scaling study (issue #245): fidelity against training-set size and model size.

Each point of the sweep is a folder with ``point.json`` (every setting of that training run) and, once scored,
``fidelity.json`` (a standard Protocol 1.0 result on the mixed track). This script collects the points, checks they
were scored the same way, and plots Spearman and verdict kappa against the number of training episodes, one line per
dynamics width.

    python benchmarks/plot_scaling.py --points /kaggle/working/scaling --out scaling.png --json scaling.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modo_sim.bench.metrics import SUCCESS_COVERAGE, core_metrics, spearman  # noqa: E402
from modo_sim.bench.verdicts import verdicts_from_rows  # noqa: E402
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

_sys.path.insert(0, str(_Path(__file__).resolve().parent))
import palette  # noqa: E402  (benchmarks/palette.py: colour-blind-safe colours)

palette.use()

SAME = ("protocol_version", "seeds", "first_seed", "horizon", "env_id")   # must match across scored points


def score(doc: dict) -> dict:
    """Spearman, core Spearman, MMRV and verdict kappa of one result file, recomputed from its rows."""
    rows = doc["policies"]
    gt = [r["gt_final_coverage"] for r in rows]
    wm = [r["wm_final_coverage"] for r in rows]
    core = core_metrics(rows)
    v = verdicts_from_rows(rows, "gt_final_coverage_per_seed", "wm_final_coverage_per_seed", SUCCESS_COVERAGE)
    return {"spearman": spearman(gt, wm), "core_spearman": core["spearman"], "mmrv": core["mmrv"],
            "kappa": None if v is None else v["kappa"],
            "false_fail_rate": None if v is None else v["false_fail_rate"],
            "false_pass_rate": None if v is None else v["false_pass_rate"]}


def collect(root: Path) -> dict:
    """All points under ``root``: scored ones with their metrics, and the ones still pending."""
    points, pending, setting = [], [], None
    for pj in sorted(Path(root).glob("*/point.json")):
        p = json.loads(pj.read_text())
        fj = pj.parent / "fidelity.json"
        if not fj.exists():
            pending.append(pj.parent.name)
            continue
        doc = json.loads(fj.read_text())
        s = doc.get("summary", {})
        here = {k: s.get(k) for k in SAME}
        if setting is None:
            setting = here
        elif here != setting:
            raise ValueError(f"{pj.parent.name} was scored differently: {here} vs {setting}")
        points.append({"name": pj.parent.name, **p, **score(doc)})
    points.sort(key=lambda r: (r["dyn_width"], r["episodes"], r.get("seed", 0)))
    return {"scoring": setting, "points": points, "pending": pending}


def plot(res: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    widths = sorted({p["dyn_width"] for p in res["points"]})
    for ax, key, label in ((axes[0], "spearman", "Spearman (ranking)"), (axes[1], "kappa", "Verdict kappa")):
        for w in widths:
            pts = [p for p in res["points"] if p["dyn_width"] == w and p.get(key) is not None]
            ax.plot([p["train_episodes"] for p in pts], [p[key] for p in pts], marker="o", label=f"dynamics width {w}")
        ax.set_xscale("log")
        ax.set_xlabel("training episodes (random play)")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[0].legend(frameon=False)
    s = res.get("scoring") or {}
    fig.suptitle(f"More data or a bigger model? Mixed track, Protocol {s.get('protocol_version')}, "
                 f"{s.get('seeds')} start states", fontsize=10)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--points", type=Path, required=True, help="folder with one sub-folder per sweep point")
    p.add_argument("--out", type=Path, default=Path("scaling.png"))
    p.add_argument("--json", type=Path, default=None, help="also write the collected table here")
    a = p.parse_args(argv)
    res = collect(a.points)
    for r in res["points"]:
        k = "–" if r["kappa"] is None else f"{r['kappa']:.3f}"
        print(f"{r['name']:24s} width {r['dyn_width']:4d}  episodes {r['train_episodes']:6d}  "
              f"Spearman {r['spearman']:.3f}  kappa {k}")
    if res["pending"]:
        print("not scored yet:", ", ".join(res["pending"]))
    if res["points"]:
        plot(res, a.out)
        print(f"-> {a.out}")
    if a.json:
        a.json.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

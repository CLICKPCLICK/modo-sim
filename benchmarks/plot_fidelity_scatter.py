"""Scatter of imagined (world-model) against true (MuJoCo) coverage for every policy.

Takes one or more Fidelity Benchmark result files and draws one panel per file: each point is a
policy, coloured by family, with the y = x line. Points below the line are policies the world
model under-rates.

    python benchmarks/plot_fidelity_scatter.py research/results/push_t/fidelity_datamix_wm_random_s0.json \
        research/results/push_t/fidelity_dose_wm_mix40_s0.json --out fidelity_scatter.png

Understands the standard output of ``benchmarks/fidelity.py`` (``policies`` with
``gt_final_coverage`` and ``wm_final_coverage``, as numbers or per-start-state lists) and the
multi-model summary files of the posts track (``gt_final_coverage`` per policy and one entry per
world model under ``runs``; pass ``--run NAME`` to pick one, default: every model except the oracle).

Copyright 2026 Priyanshu Yadav. Apache-2.0.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

_sys.path.insert(0, str(_Path(__file__).resolve().parent))
import palette  # noqa: E402  (benchmarks/palette.py: colour-blind-safe colours)

palette.use()

BLUE, ORANGE, AQUA, GREY = palette.BLUE, palette.ORANGE, palette.GREEN, palette.GREY
INK, QUIET, GRID = palette.INK, palette.QUIET, palette.GRID
FAMILIES = {
    "Diffusion Policy": (BLUE, "o"),
    "Scripted planner": (ORANGE, "^"),
    "Behaviour cloning": (AQUA, "D"),
    "Reference (random, hold)": (GREY, "s"),
}


def family(name: str) -> str:
    if name.startswith("dp_"):
        return "Diffusion Policy"
    if name.startswith("expert"):
        return "Scripted planner"
    if name.startswith("bc_"):
        return "Behaviour cloning"
    return "Reference (random, hold)"


def _mean(v) -> float:
    return float(sum(v) / len(v)) if isinstance(v, list) else float(v)


def load_panels(path: Path, run: str | None) -> list[tuple[str, list[tuple[str, float, float]]]]:
    """Return [(panel title, [(policy, true, imagined), ...])] for one result file."""
    d = json.loads(path.read_text())
    if isinstance(d.get("policies"), list) and d["policies"] and isinstance(d["policies"][0], dict):
        pts = [(p["policy"], _mean(p["gt_final_coverage"]), _mean(p["wm_final_coverage"])) for p in d["policies"]]
        return [(path.stem, pts)]
    if isinstance(d.get("gt_final_coverage"), dict) and isinstance(d.get("runs"), dict):
        gt = d["gt_final_coverage"]
        names = [run] if run else [k for k in d["runs"] if "oracle" not in k]
        panels = []
        for name in names:
            wm = d["runs"][name]["wm_final_coverage"]
            panels.append((f"{path.stem}: {name}", [(k, float(gt[k]), float(wm[k])) for k in gt if k in wm]))
        return panels
    raise SystemExit(f"{path}: not a Fidelity Benchmark result file this script understands")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", type=Path, nargs="+", help="Result JSON files from benchmarks/fidelity.py")
    ap.add_argument("--run", default=None, help="For multi-model files: the world model to plot")
    ap.add_argument("--titles", nargs="*", default=None, help="Panel titles, one per panel")
    ap.add_argument("--out", type=Path, default=Path("fidelity_scatter.png"))
    args = ap.parse_args()

    panels = [p for f in args.files for p in load_panels(f, args.run)]
    if args.titles:
        panels = [(t, pts) for t, (_, pts) in zip(args.titles, panels)]
    n = len(panels)
    cols = min(n, 3)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.2 * rows), squeeze=False)
    seen: set[str] = set()
    for ax, (title, pts) in zip(axes.flat, panels):
        ax.plot([0, 1], [0, 1], color=QUIET, lw=1, ls="--", zorder=1)
        for name, true, imag in pts:
            fam = family(name)
            color, marker = FAMILIES[fam]
            ax.scatter(
                true,
                imag,
                s=46,
                color=color,
                marker=marker,
                edgecolor="white",
                linewidth=1.2,
                zorder=3,
                label=fam if fam not in seen else None,
            )
            seen.add(fam)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_xlabel("Coverage in physics (MuJoCo)", fontsize=9, color=QUIET)
        ax.set_ylabel("Coverage inside the world model", fontsize=9, color=QUIET)
        ax.tick_params(labelsize=8, colors=QUIET)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    handles, labels = [], []
    for ax in axes.flat:
        h, lab = ax.get_legend_handles_labels()
        handles += h
        labels += lab
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

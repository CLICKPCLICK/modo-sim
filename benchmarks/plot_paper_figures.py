"""Paper figures for the Modo Fidelity Benchmark, drawn from the JSON files in research/results/.

    python benchmarks/plot_paper_figures.py [--results research/results] [--out research/paper/figures]

Writes PDF (for LaTeX) and PNG (for the README) versions of:

* ``fig_family_scatter``: physics coverage vs world-model coverage per policy, coloured by policy
  family, for the mixed-family pools on Push-T (GPU world model) and Push-L (CPU world model),
  with the physics oracle for reference. Points below the diagonal are under-rated.
* ``fig_fidelity_summary``: Spearman and MMRV of each world model next to the physics oracle,
  across every pool the benchmark has scored.
* ``fig_drift``: open-loop T-block position error against prediction horizon for the CPU and
  GPU world models on Push-T and the CPU model on Push-L.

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


def find_result(root, name: str) -> Path:
    """A result file by name anywhere under ``root`` (results are grouped by track in subfolders)."""
    hits = sorted(Path(root).rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {root}")
    return hits[0]

BLUE, ORANGE, AQUA = palette.BLUE, palette.ORANGE, palette.GREEN  # Okabe-Ito categorical slots
GREY, INK, QUIET, GRID = palette.GREY, palette.INK, palette.QUIET, palette.GRID


def family(name: str) -> str:
    if name.startswith("dp_"):
        return "Diffusion Policy checkpoints"
    if name.startswith("expert"):
        return "Scripted expert + noise"
    return "References (random, hold)"


STYLE = {
    "Diffusion Policy checkpoints": dict(color=BLUE, marker="o"),
    "Scripted expert + noise": dict(color=ORANGE, marker="^"),
    "References (random, hold)": dict(color=GREY, marker="s"),
}


def _axes_style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(QUIET)
    ax.tick_params(colors=QUIET, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def load(p: Path) -> dict:
    return json.loads(p.read_text())


def fig_family_scatter(res: Path, out: Path) -> None:
    panels = [
        ("Push-T, GPU world model (17 policies, 50 seeds)", "fidelity_mixed_families_wm_gpu.json",
         "fidelity_mixed_families_oracle.json"),
        ("Push-L, CPU world model (12 policies, 20 seeds)", "fidelity_pushl_mixed_families_wm.json",
         "fidelity_pushl_mixed_families_oracle.json"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.3), constrained_layout=True)
    for ax, (title, wm_f, or_f) in zip(axes, panels):
        wm, orc = load(find_result(res, wm_f)), load(find_result(res, or_f))
        ax.plot([0, 1], [0, 1], color=QUIET, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        seen = set()
        for r in wm["policies"]:
            fam = family(r["policy"])
            st = STYLE[fam]
            ax.scatter(r["gt_final_coverage"], r["wm_final_coverage"], s=46, color=st["color"], marker=st["marker"],
                       edgecolor="white", linewidth=1.2, zorder=3, label=fam if fam not in seen else None)
            seen.add(fam)
        ax.scatter([r["gt_final_coverage"] for r in orc["policies"]], [r["wm_final_coverage"] for r in orc["policies"]],
                   s=30, facecolor="none", edgecolor=GREY, linewidth=1, zorder=2, label="Physics oracle (same policies)")
        s_wm, s_or = wm["summary"], orc["summary"]
        ax.text(0.03, 0.97, f"World model: Spearman {s_wm['spearman']:.2f}, MMRV {s_wm['mmrv']:.3f}\n"
                            f"Oracle: Spearman {s_or['spearman']:.2f}, MMRV {s_or['mmrv']:.3f}",
                transform=ax.transAxes, va="top", fontsize=8.5, color=INK)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Coverage in physics (MuJoCo)", fontsize=9, color=INK)
        ax.set_ylabel("Coverage inside the model", fontsize=9, color=INK)
        _axes_style(ax)
    axes[0].legend(loc="lower right", fontsize=8, frameon=False)
    fig.suptitle("The world model under-rates the scripted expert more than the Diffusion Policies "
                 "(below the diagonal = under-rated)", fontsize=10.5, color=INK, x=0.01, ha="left")
    _save(fig, out / "fig_family_scatter")


def fig_fidelity_summary(res: Path, out: Path) -> None:
    import numpy as np

    rows = []  # (label, wm_spearman list, wm_mmrv list, oracle spearman, oracle mmrv)

    def s(f):
        return load(find_result(res, f))["summary"]

    gpu = [load(find_result(res, "kaggle_run2_gpu.json"))["world_models"]["wm_gpu"]["summary"],
           s("fidelity_v01_wm_gpu_s1.json"), s("fidelity_v01_wm_gpu_s2.json")]
    gpu_or = load(find_result(res, "kaggle_run2_gpu.json"))["world_models"]["oracle"]["summary"]
    rows.append(("Push-T GPU, DP family\n(12 policies, 3 seeds)", gpu, gpu_or))
    cpu = [s(f"fidelity_v01_cpu_rand_s{k}.json") for k in range(3)]
    rows.append(("Push-T CPU, DP family\n(12 policies, 3 seeds)", cpu, s("fidelity_v01_cpu_oracle.json")))
    rows.append(("Push-T GPU, expert family\n(7 policies)", [s("fidelity_expert_family_wm_gpu.json")],
                 s("fidelity_expert_family_oracle.json")))
    rows.append(("Push-T GPU, both families\n(17 policies)", [s("fidelity_mixed_families_wm_gpu.json")],
                 s("fidelity_mixed_families_oracle.json")))
    pl = [s(f) for f in ("fidelity_pushl_cpu_wm.json", "fidelity_pushl_cpu_wm_s1.json", "fidelity_pushl_cpu_wm_s2.json")]
    rows.append(("Push-L CPU, DP family\n(9 policies, 3 seeds)", pl, s("fidelity_pushl_cpu_oracle.json")))
    rows.append(("Push-L CPU, both families\n(12 policies)", [s("fidelity_pushl_mixed_families_wm.json")],
                 s("fidelity_pushl_mixed_families_oracle.json")))

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.3), sharey=True, layout="constrained")
    ys = np.arange(len(rows))[::-1]
    for ax, key, xlabel in ((axes[0], "spearman", "Spearman (higher = same order as physics)"),
                            (axes[1], "mmrv", "MMRV (lower = fewer big rank errors)")):
        for y, (_, wms, orc) in zip(ys, rows):
            vals = np.array([w[key] for w in wms])
            ax.plot([orc[key], vals.mean()], [y, y], color=GRID, linewidth=2, zorder=1)
            ax.scatter(orc[key], y, s=44, facecolor="white", edgecolor=QUIET, linewidth=1.4, zorder=2,
                       label="Physics oracle" if y == ys[0] else None)
            if len(vals) > 1:
                ax.errorbar(vals.mean(), y, xerr=vals.std(), fmt="none", ecolor=BLUE, elinewidth=1.4, capsize=3,
                            zorder=3)
            ax.scatter(vals.mean(), y, s=46, color=BLUE, edgecolor="white", linewidth=1.2, zorder=4,
                       label="World model v0 (mean ± std over seeds)" if y == ys[0] else None)
        ax.set_xlabel(xlabel, fontsize=9, color=INK)
        _axes_style(ax)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ys, [r[0] for r in rows], fontsize=8.5, color=INK)
    axes[0].set_xlim(0.6, 1.02)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, fontsize=8, frameon=False)
    fig.suptitle("Within one family the world model nears the physics oracle; mixing families opens the gap",
                 fontsize=10.5, color=INK, x=0.01, ha="left")
    _save(fig, out / "fig_fidelity_summary")


def fig_drift(res: Path, out: Path) -> None:
    curves = [
        ("Push-T, GPU world model", load(find_result(res, "kaggle_run1_gpu.json"))["world_model_eval"], BLUE, "o"),
        ("Push-T, CPU world model", load(find_result(res, "world_model_v0_cpu_eval.json")), AQUA, "s"),
        ("Push-L, CPU world model", load(find_result(res, "world_model_pushl_cpu_eval.json")), ORANGE, "^"),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 3.9), constrained_layout=True)
    for name, ev, color, marker in curves:
        h, e = ev["horizons"], ev["t_block_pos_err_cm"]
        ax.plot(h, e, color=color, linewidth=2, marker=marker, markersize=6, markeredgecolor="white")
        ax.annotate(f"{name}  {e[-1]:.1f} cm", (h[-1], e[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=INK)
    ax.set_xlabel("Prediction horizon (steps at 50 Hz; 50 steps = 1 s)", fontsize=9, color=INK)
    ax.set_ylabel("T-block position error (cm)", fontsize=9, color=INK)
    ax.set_xlim(0, 78)
    ax.set_ylim(0, None)
    ax.set_title("Open-loop drift grows fastest on the L-shaped block", fontsize=10.5, color=INK, loc="left")
    _axes_style(ax)
    _save(fig, out / "fig_drift")


def _save(fig, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=170)
    plt.close(fig)
    print("wrote", stem.with_suffix(".pdf"), stem.with_suffix(".png"))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, default=Path("research/results"))
    p.add_argument("--out", type=Path, default=Path("research/paper/figures"))
    a = p.parse_args()
    fig_family_scatter(a.results, a.out)
    fig_fidelity_summary(a.results, a.out)
    fig_drift(a.results, a.out)


if __name__ == "__main__":
    main()

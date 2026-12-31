# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""README figure "rankings right, verdicts wrong": one result file, light and dark versions (issue #585).

Left: the true (physics) and imagined (world-model) mean coverage of every policy, sorted by the true score. The
policies whose places differ between the two orders, and those between them, are named in colour. Right: the
per-episode verdicts of the scripted planner at noise 0, one square per start state: pass in both, fail in both,
or disagree (outlined when physics passed). Titles carry Spearman without and with the two trivial policies,
and agreement, false-fail rate and kappa over all episodes.

    python benchmarks/plot_rank_vs_verdict.py \\
        research/results/push_t/fidelity_wm_big_mix20_s0_mixed_80seeds_p10_test_kaggle_run88b.json \\
        --out docs/assets/readme/rank-vs-verdict
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modo_sim.bench.metrics import SUCCESS_COVERAGE, spearman  # noqa: E402
from modo_sim.bench.verdicts import verdict_agreement  # noqa: E402
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

_sys.path.insert(0, str(_Path(__file__).resolve().parent))
import palette  # noqa: E402  (benchmarks/palette.py: colour-blind-safe colours)

palette.use()

THEMES = {
    "light": {"bg": "#edf1f5", "ink": "#1d2433", "quiet": "#5b6475", "grid": "#d6dbe2", "true": palette.GREEN,
              "wm": palette.ORANGE, "fail": "#d4d9de"},
    "dark": {"bg": "#161b22", "ink": "#e6edf3", "quiet": "#9aa4b2", "grid": "#30363d", "true": palette.GREEN,
             "wm": palette.ORANGE, "fail": "#3a424c"},
}
TRIVIAL = ("random", "hold")
VERDICT_POLICY = "expert_eps0"


def label(name: str) -> str:
    if name.startswith("expert_eps"):
        return f"scripted planner, noise {name[len('expert_eps'):]}"
    if name.startswith("dp_pusht_state_step"):
        return f"Diffusion Policy, {int(name.split('step')[-1]) // 1000}k steps"
    return name


def summarise(doc: dict) -> dict:
    P = doc["policies"]
    g = {p["policy"]: float(np.mean(p["gt_final_coverage_per_seed"])) for p in P}
    w = {p["policy"]: float(np.mean(p["wm_final_coverage_per_seed"])) for p in P}
    nontrivial = [k for k in g if k not in TRIVIAL]
    true_order = sorted(nontrivial, key=lambda k: -g[k])
    wm_order = sorted(nontrivial, key=lambda k: -w[k])
    moved = [i for i, k in enumerate(true_order) if wm_order.index(k) != i]
    swapped = set(true_order[min(moved): max(moved) + 1]) if moved else set()
    ep = next(p for p in P if p["policy"] == VERDICT_POLICY)
    G = np.asarray(ep["gt_final_coverage_per_seed"]) >= SUCCESS_COVERAGE
    W = np.asarray(ep["wm_final_coverage_per_seed"]) >= SUCCESS_COVERAGE
    GA = np.concatenate([np.asarray(p["gt_final_coverage_per_seed"]) >= SUCCESS_COVERAGE for p in P])
    WA = np.concatenate([np.asarray(p["wm_final_coverage_per_seed"]) >= SUCCESS_COVERAGE for p in P])
    return {"true": g, "wm": w, "order": sorted(g, key=lambda k: -g[k]), "swapped": swapped,
            "spearman_nontrivial": float(spearman([g[k] for k in nontrivial], [w[k] for k in nontrivial])),
            "spearman_all": float(spearman([g[k] for k in g], [w[k] for k in g])), "G": G, "W": W,
            "agree": float(np.mean(G == W)), "false_fail": float(np.sum(G & ~W)) / max(1, int(G.sum())),
            "kappa_all": float(verdict_agreement(GA, WA)["kappa"]), "n_nontrivial": len(nontrivial),
            "n_states": len(G)}


def draw(s: dict, theme: str, source: str, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    c = THEMES[theme]
    fig = plt.figure(figsize=(14.3, 5.98), dpi=100, facecolor=c["bg"])
    ax = fig.add_axes((0.21, 0.16, 0.37, 0.62), facecolor=c["bg"])
    order = s["order"]
    y = np.arange(len(order))[::-1]
    for yi, k in zip(y, order):
        ax.plot([s["true"][k], s["wm"][k]], [yi, yi], color=c["wm"], lw=1.2, zorder=1)
        ax.scatter(s["true"][k], yi, s=90, color=c["true"], zorder=3)
        ax.scatter(s["wm"][k], yi, s=90, facecolor=c["bg"], edgecolor=c["wm"], linewidth=2.5, zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels([label(k) for k in order], fontsize=13)
    for t, k in zip(ax.get_yticklabels(), order):
        t.set_color(c["wm"] if k in s["swapped"] else c["ink"])
        t.set_fontweight("bold" if k in s["swapped"] else "normal")
    ax.set_xlim(0, 1)
    ax.set_xlabel(f"final coverage, mean of {s['n_states']} locked test start states", fontsize=13, color=c["ink"])
    ax.tick_params(colors=c["ink"], labelsize=13, length=0)
    ax.grid(axis="x", color=c["grid"])
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(c["ink"])
    ax.scatter([], [], s=90, color=c["true"], label="physics (true)")
    ax.scatter([], [], s=90, facecolor=c["bg"], edgecolor=c["wm"], linewidth=2.5, label="world model (imagined)")
    leg = ax.legend(loc="lower right", frameon=False, fontsize=11.5)
    for t in leg.get_texts():
        t.set_color(c["ink"])
    ax.set_title(f"Ranking: Spearman {s['spearman_nontrivial']:.2f}\n{s['n_nontrivial']} non-trivial policies; "
                 f"{s['spearman_all']:.2f} with random and hold", loc="left", fontsize=14, fontweight="bold",
                 color=c["ink"])
    gx = fig.add_axes((0.645, 0.16, 0.325, 0.62), facecolor=c["bg"])
    cols = 10
    rows = int(np.ceil(s["n_states"] / cols))
    for i, (gp, wp) in enumerate(zip(s["G"], s["W"])):
        r, q = divmod(i, cols)
        face = c["true"] if gp and wp else (c["fail"] if not gp and not wp else c["wm"])
        edge = c["true"] if gp and not wp else c["bg"]
        gx.add_patch(Rectangle((q, rows - 1 - r), 0.92, 0.92, facecolor=face, edgecolor=edge, linewidth=2.2))
    gx.set_xlim(-0.05, cols)
    gx.set_ylim(-0.05, rows)
    gx.set_aspect("equal")
    gx.axis("off")
    gx.set_title(f"Verdicts: scripted planner, {s['n_states']} episodes\nagree {s['agree']:.2f} · false fail "
                 f"{s['false_fail']:.2f} · kappa (all) {s['kappa_all']:.2f}", loc="left", fontsize=14,
                 fontweight="bold", color=c["ink"])
    fig.text(0.64, 0.07, "green: pass in both · grey: fail in both\nlavender: disagree (outlined: physics passed)",
             fontsize=10, color=c["quiet"])
    fig.text(0.02, 0.02, f"Source: {source}", fontsize=8.5, color=c["quiet"])
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=c["bg"])
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("result", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "docs" / "assets" / "readme" / "rank-vs-verdict",
                   help="path prefix; writes PREFIX-light.png and PREFIX-dark.png")
    p.add_argument("--note", default="Protocol 1.0, world model trained with 20% expert data, seed 0")
    a = p.parse_args(argv)
    s = summarise(json.loads(a.result.read_text()))
    try:
        rel = a.result.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        rel = a.result.name
    for theme in THEMES:
        path = a.out.with_name(f"{a.out.name}-{theme}.png")
        draw(s, theme, f"{rel} ({a.note})", path)
        print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

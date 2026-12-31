# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Per-start-state pass/fail agreement for one Fidelity result file, as a grid.

Spearman compares each policy's average score, so a world model can rank policies well while getting single
episodes wrong. This plot shows every (policy, start state) episode: it passes or fails in physics and in
imagination (final coverage at least ``--threshold``), and each cell is coloured by whether the two agree.

    python benchmarks/plot_verdict_agreement.py \\
        research/results/push_t/fidelity_wm_big_mix20_s0_80seeds_kaggle_run75a.json --out verdicts.png
    python benchmarks/plot_verdict_agreement.py result.json --threshold 0.9

Works on any result that stores ``gt_final_coverage_per_seed`` and ``wm_final_coverage_per_seed`` per policy
(Push-T tasks), or ``gt_success_per_seed`` and ``wm_success_per_seed`` (pick-and-place, already pass/fail).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

_sys.path.insert(0, str(_Path(__file__).resolve().parent))
import palette  # noqa: E402  (benchmarks/palette.py: colour-blind-safe colours)

palette.use()

# Cell codes and colours (colour-blind safe: blue, orange and two greys).
BOTH_PASS, BOTH_FAIL, FALSE_PASS, FALSE_FAIL = 0, 1, 2, 3
LABELS = {
    BOTH_PASS: "agree: pass",
    BOTH_FAIL: "agree: fail",
    FALSE_PASS: "false pass (imagined pass, true fail)",
    FALSE_FAIL: "false fail (imagined fail, true pass)",
}
COLOURS = {BOTH_PASS: "#c7d2de", BOTH_FAIL: "#6b7785", FALSE_PASS: palette.VERMILLION, FALSE_FAIL: palette.BLUE}


def verdict_grid(result: dict, threshold: float = 0.95) -> tuple[list[str], np.ndarray]:
    """Return policy names and a (policies, start states) array of cell codes.

    Coverage-based results pass when the final coverage is at least ``threshold``; success-based results
    (``*_success_per_seed``) are used as they are.
    """
    names, rows = [], []
    for r in result["policies"]:
        if "gt_final_coverage_per_seed" in r:
            g = np.asarray(r["gt_final_coverage_per_seed"], float) >= threshold
            w = np.asarray(r["wm_final_coverage_per_seed"], float) >= threshold
        elif "gt_success_per_seed" in r:
            g = np.asarray(r["gt_success_per_seed"], float) > 0.5
            w = np.asarray(r["wm_success_per_seed"], float) > 0.5
        else:
            raise ValueError(f"policy {r.get('policy')!r} has no per-start-state scores in this file")
        code = np.where(g & w, BOTH_PASS, np.where(~g & ~w, BOTH_FAIL, np.where(w & ~g, FALSE_PASS, FALSE_FAIL)))
        names.append(r["policy"])
        rows.append(code)
    if len({len(c) for c in rows}) != 1:
        raise ValueError("policies were scored on different numbers of start states")
    return names, np.stack(rows)


def agreement_table(names: list[str], grid: np.ndarray) -> list[dict]:
    """Per policy: agreement rate, false-pass and false-fail counts, and true and imagined pass rates."""
    out = []
    for name, row in zip(names, grid):
        n = len(row)
        true_pass = np.isin(row, (BOTH_PASS, FALSE_FAIL)).sum()
        imag_pass = np.isin(row, (BOTH_PASS, FALSE_PASS)).sum()
        out.append({"policy": name, "n": int(n),
                    "agreement": float(np.isin(row, (BOTH_PASS, BOTH_FAIL)).mean()),
                    "false_pass": int((row == FALSE_PASS).sum()), "false_fail": int((row == FALSE_FAIL).sum()),
                    "true_pass_rate": float(true_pass / n), "imagined_pass_rate": float(imag_pass / n)})
    return out


def plot(names: list[str], grid: np.ndarray, title: str, out: Path) -> None:
    """Draw the grid with a legend and the agreement rate of each policy at the right."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    table = agreement_table(names, grid)
    n_pol, n_seed = grid.shape
    fig_w = min(16.0, 3.5 + 0.11 * n_seed)
    fig, ax = plt.subplots(figsize=(fig_w, 1.6 + 0.32 * n_pol), dpi=150)
    cmap = ListedColormap([COLOURS[k] for k in sorted(COLOURS)])
    ax.imshow(grid, cmap=cmap, vmin=-0.5, vmax=3.5, aspect="auto", interpolation="nearest")
    ax.set_yticks(range(n_pol), names, fontsize=8)
    ax.set_xlabel("start state (index)", fontsize=9)
    ax.tick_params(axis="x", labelsize=7)
    for i, t in enumerate(table):
        ax.text(n_seed - 0.3, i, f"  {100 * t['agreement']:.0f}% agree", va="center", fontsize=7.5, clip_on=False)
    ax.set_title(title, fontsize=9, loc="left")
    handles = [Patch(facecolor=COLOURS[k], label=LABELS[k]) for k in sorted(LABELS)]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.18 - 0.6 / max(n_pol, 1)),
              ncol=2, fontsize=8, frameon=False)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Command line: one result JSON in, one PNG out, the per-policy table printed."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("result", type=Path, help="a Fidelity Benchmark result JSON")
    p.add_argument("--threshold", type=float, default=0.95,
                   help="final coverage needed to pass (default 0.95, the environment's success rule)")
    p.add_argument("--out", type=Path, default=Path("verdict_agreement.png"))
    a = p.parse_args()

    result = json.loads(a.result.read_text())
    names, grid = verdict_grid(result, a.threshold)
    table = agreement_table(names, grid)
    print(f"{'policy':28s} {'agree':>6s} {'false pass':>10s} {'false fail':>10s} {'true pass':>9s} {'imagined':>9s}")
    for t in table:
        print(f"{t['policy']:28s} {t['agreement']:6.2f} {t['false_pass']:10d} {t['false_fail']:10d} "
              f"{t['true_pass_rate']:9.2f} {t['imagined_pass_rate']:9.2f}")
    total = np.isin(grid, (BOTH_PASS, BOTH_FAIL)).mean()
    print(f"all episodes: agreement {total:.3f} over {grid.size} (policy, start state) pairs")
    title = (f"{a.result.name}: {grid.shape[1]} start states, "
             f"pass = final coverage >= {a.threshold:g}; overall agreement {100 * total:.0f}%")
    plot(names, grid, title, a.out)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()

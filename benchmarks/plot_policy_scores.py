"""Grouped bars of true (MuJoCo) and imagined (world-model) final coverage per policy, from one result file.

    python benchmarks/plot_policy_scores.py research/results/push_t/fidelity_wm_big_mix20_s0_mixed_80seeds_v02_kaggle_run79d.json \
        --out policy_scores.png

Policies are sorted by true score, so a bar pair that breaks the order, or an imagined bar far from its true bar,
shows at once where the world model is biased. Works on any Fidelity Benchmark result file with per-policy
``gt_final_coverage`` and ``wm_final_coverage`` (numbers or per-start-state lists). Colours are from the
Okabe-Ito colour-blind-safe palette.

Copyright 2026 Priyanshu Yadav. Apache-2.0.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import sys as _sys  # noqa: E402

_sys.path.insert(0, str(Path(__file__).resolve().parent))
import palette  # noqa: E402  (benchmarks/palette.py: colour-blind-safe colours)

TRUE_C, IMAGINED_C = palette.BLUE, palette.ORANGE
INK, QUIET, GRID = palette.INK, palette.QUIET, palette.GRID


def _mean(v) -> float:
    return float(np.mean(v)) if isinstance(v, list) else float(v)


def policy_scores(result: dict) -> list[tuple[str, float, float]]:
    """``(policy, true, imagined)`` for every policy, sorted by true score (highest first)."""
    rows = []
    for p in result["policies"]:
        if "gt_final_coverage" not in p or "wm_final_coverage" not in p:
            raise ValueError(f"policy {p.get('policy')!r} has no gt_final_coverage / wm_final_coverage")
        rows.append((p["policy"], _mean(p["gt_final_coverage"]), _mean(p["wm_final_coverage"])))
    return sorted(rows, key=lambda r: -r[1])


def plot(result: dict, out: Path, title: str | None = None) -> Path:
    rows = policy_scores(result)
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(max(5.0, 0.6 * len(rows) + 1.5), 3.4))
    w = 0.38
    ax.bar(x - w / 2, [r[1] for r in rows], w, color=TRUE_C, label="true (MuJoCo)")
    ax.bar(x + w / 2, [r[2] for r in rows], w, color=IMAGINED_C, label="imagined (world model)", hatch="//",
           edgecolor="white", linewidth=0)
    ax.set_xticks(x, [r[0] for r in rows], rotation=40, ha="right", fontsize=7.5, color=INK)
    ax.set_ylabel("Mean final coverage", color=INK)
    ax.set_ylim(0, 1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=QUIET)
    ax.legend(frameon=False, fontsize=8)
    s = result.get("summary", {})
    ax.set_title(title or f"{s.get('world_model', '')}  Spearman {s.get('spearman', float('nan')):.2f}",
                 fontsize=9, color=QUIET)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("result", type=Path, help="A Fidelity Benchmark result JSON file.")
    p.add_argument("--out", type=Path, default=Path("policy_scores.png"))
    p.add_argument("--title", default=None)
    a = p.parse_args(argv)
    print(plot(json.loads(a.result.read_text(encoding="utf-8")), a.out, a.title))


if __name__ == "__main__":
    main()

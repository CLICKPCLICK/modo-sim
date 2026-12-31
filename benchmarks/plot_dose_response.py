# SPDX-License-Identifier: Apache-2.0
"""Plot world-model fidelity against the share of expert episodes in training.

    python -m pip install matplotlib
    python benchmarks/plot_dose_response.py
    python benchmarks/plot_dose_response.py --metric mmrv --out mmrv.png
"""

import argparse
import json
from pathlib import Path


import numpy as np
from matplotlib.figure import Figure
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

LABELS = {
    "spearman": "Spearman rank correlation",
    "mmrv": "MMRV",
    "mean_abs_gap": "Mean absolute coverage gap",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--metric", choices=LABELS, default="spearman")
    parser.add_argument("--results", type=Path, default=Path("research/results"), help="directory with the summary JSON")
    parser.add_argument("--out", type=Path, help="PNG path (default: paper/figures/dose_response_<metric>.png)")
    args = parser.parse_args()

    metric = args.metric
    data = json.loads(find_result(args.results, "expert_dose_response_summary.json").read_text())
    rows = sorted(data["rows"], key=lambda row: row["expert_share_pct"])
    shares = [row["expert_share_pct"] for row in rows]
    mean = np.array([row[metric]["mean"] for row in rows])
    std = np.array([row[metric]["std"] for row in rows])

    fig = Figure(figsize=(6.4, 3.9), constrained_layout=True)
    ax = fig.subplots()
    ax.plot(shares, mean, "o-", color=palette.BLUE, markeredgecolor="white", linewidth=2, label="World model mean")
    ax.fill_between(shares, mean - std, mean + std, color=palette.BLUE, alpha=0.18, label="±1 SD across seeds")
    ax.axhline(data["oracle"][metric], color=palette.QUIET, linestyle="--", label="Physics oracle")
    ax.set(xticks=shares, xlabel="Expert share in training (%)", ylabel=LABELS[metric])
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color=palette.GRID)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3, fontsize=9, frameon=False)

    out = args.out or Path(f"research/paper/figures/dose_response_{metric}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    print("wrote", out)


if __name__ == "__main__":
    main()

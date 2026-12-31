# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Plot a divergence result (``benchmarks/divergence.py``): mean block error per step for each policy family.

    python benchmarks/plot_divergence.py divergence.json --out divergence.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

_sys.path.insert(0, str(_Path(__file__).resolve().parent))
import palette  # noqa: E402  (benchmarks/palette.py: colour-blind-safe colours)

palette.use()


def plot(result: dict, out: str | Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.6), dpi=150)
    for fam, s in sorted(result["families"].items()):
        curve = s["mean_block_error_cm"]
        m = s["median_time_to_divergence"]
        label = f"{fam} (median divergence {'>' + str(s['censored_at']) if m is None else int(m)} steps)"
        ax.plot(range(len(curve)), curve, lw=1.6, label=label)
    ax.axhline(result["threshold_cm"], color=palette.GREY, lw=0.8, ls="--")
    ax.set_xlabel("Steps after the hand-over to the world model")
    ax.set_ylabel("Mean block position error (cm)")
    ax.set_title(f"Imagined vs physics: {result.get('world_model_name') or result['world_model']}", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    out = Path(out)
    fig.savefig(out)
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("result", type=Path)
    p.add_argument("--out", type=Path, default=Path("divergence.png"))
    a = p.parse_args(argv)
    print(plot(json.loads(a.result.read_text()), a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

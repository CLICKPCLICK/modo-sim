# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Prepare generated pages for the Modo website.

The site's pages live in ``docs/``. Only the leaderboard is generated, from
``benchmarks/LEADERBOARD.md`` (kept there because the benchmark links to it), with its
relative links turned into GitHub links.

    python website/build.py && mkdocs build -f website/mkdocs.yml
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BLOB = "https://github.com/CLICKPCLICK/modo-sim/blob/main/"
TREE = "https://github.com/CLICKPCLICK/modo-sim/tree/main/"


def main() -> None:
    board = (ROOT / "benchmarks" / "LEADERBOARD.md").read_text()

    def repl(m: re.Match) -> str:
        text, target = m.group(1), m.group(2)
        if target.startswith(("http://", "https://", "mailto:", "#")):
            return m.group(0)
        path = (Path("benchmarks") / target.split("#")[0]).as_posix()
        path = str(Path(path)).replace("benchmarks/../", "")
        base = TREE if (ROOT / path).is_dir() else BLOB
        return f"[{text}]({base}{path})"

    board = re.sub(r"\[((?:[^\[\]]|\[[^\]]*\])*)\]\(([^)\s]+)\)", repl, board)
    board = board.replace("# Modo Fidelity Benchmark: leaderboard", "# Leaderboard", 1)
    board += "\n\n[Submit your result](submit.md){ .md-button .md-button--primary }\n"
    out = ROOT / "docs" / "benchmark" / "leaderboard.md"
    out.write_text(board)
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()

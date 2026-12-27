# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Check that every repository file named in the main docs exists.

    python scripts/check_doc_references.py          # exit 1 and list the missing files

Scans README.md, docs/**/*.md (not the changelog, which records history) and research/results/*.md for paths in
backticks or Markdown links. Brace patterns are expanded the way the docs write them: groups with the same number
of options are paired (``a{0,1}_run{x,y}`` names ``a0_runx`` and ``a1_runy``), groups of different sizes are
combined. In research/results/README.md a bare file name may live in any results subfolder. A result the docs
cite must be retrievable from the repository; mark planned runs as planned instead of giving them a run number.
"""

from __future__ import annotations

import itertools
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIXES = ("research/", "benchmarks/", "modo_sim/", "scripts/", "docs/", "examples/", "tests/", "action/",
            ".github/")
SKIP = {"docs/changelog.md"}


def expand(s: str) -> list[str]:
    groups = list(re.finditer(r"\{([^{}]*)\}", s))
    if not groups:
        return [s]
    opts = [g.group(1).split(",") for g in groups]
    by_len: dict[int, list[int]] = {}
    for i, o in enumerate(opts):
        by_len.setdefault(len(o), []).append(i)
    buckets = [[{i: opts[i][k] for i in idx} for k in range(n)] for n, idx in by_len.items()]
    out = []
    for combo in itertools.product(*buckets):
        pick = {k: v for d in combo for k, v in d.items()}
        t, last = "", 0
        for i, g in enumerate(groups):
            t += s[last:g.start()] + pick[i]
            last = g.end()
        out.append(t + s[last:])
    return out


def doc_files(root: Path) -> list[Path]:
    files = [root / "README.md", *sorted((root / "docs").rglob("*.md")), *sorted((root / "research/results").glob("*.md"))]
    return [f for f in files if f.exists() and f.relative_to(root).as_posix() not in SKIP]


def missing(root: Path = ROOT) -> list[tuple[str, str]]:
    results = root / "research" / "results"
    names = {p.name for p in results.rglob("*") if p.is_file()} if results.exists() else set()
    out = []
    for f in doc_files(root):
        text = f.read_text(encoding="utf-8")
        for ref in re.findall(r"`([^`\s]+)`", text) + re.findall(r"\]\(([^)\s#]+)", text):
            if ref.startswith(("http", "mailto:")) or any(c in ref for c in "*<>$") or "..." in ref:
                continue
            for path in expand(ref):
                if path.startswith(PREFIXES):
                    target = root / path
                elif f.parent == results and re.fullmatch(r"[\w./-]+\.(json|md|py|ipynb|csv)", path):
                    target = f.parent / path
                    if not target.exists() and "/" not in path and path in names:
                        continue
                else:
                    continue
                if not target.exists():
                    out.append((f.relative_to(root).as_posix(), path))
    return out


def main() -> int:
    bad = missing()
    for doc, path in bad:
        print(f"{doc}: {path} does not exist")
    print(f"{len(bad)} missing file reference(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

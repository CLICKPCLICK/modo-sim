# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Data for the Modo leaderboard Space, computed exactly as ``benchmarks/LEADERBOARD.md`` is.

The tables come from ``scripts/make_leaderboard.py`` (``render_table``) applied to
``benchmarks/leaderboard_tables.json`` and the result files in ``research/results/``, so every number matches
the markdown leaderboard. ``MODO_SIM_ROOT`` points to a modo-sim checkout; without it the Space clones the
repository once at start-up.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess

REPO = "https://github.com/CLICKPCLICK/modo-sim"
BLOB = f"{REPO}/blob/main"


def repo_root() -> Path:
    """A modo-sim checkout: ``MODO_SIM_ROOT`` if set, otherwise a shallow clone in ``/tmp/modo-sim``."""
    if os.environ.get("MODO_SIM_ROOT"):
        return Path(os.environ["MODO_SIM_ROOT"])
    root = Path("/tmp/modo-sim")
    if not (root / "benchmarks" / "leaderboard_tables.json").exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1", REPO, str(root)], check=True)
    return root


def _generator(root: Path):
    spec = importlib.util.spec_from_file_location("make_leaderboard", root / "scripts" / "make_leaderboard.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Leaderboard:
    """Tables, rows, per-policy scores and links of the Modo leaderboard."""

    TITLES = {"gpu": "Push-T, GPU track", "cpu": "Push-T, CPU track", "mixed-family": "Push-T, mixed families",
              "push-l": "Push-L", "push-l-mixed": "Push-L, mixed families", "posts": "Push-T with posts",
              "mixed-v1-ensemble": "Push-T, mixed families: ensemble of 3 training seeds (not ranked)"}

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root else repo_root()
        self.gen = _generator(self.root)
        self.tables = json.loads((self.root / "benchmarks" / "leaderboard_tables.json").read_text(encoding="utf-8"))["tables"]
        reg = self.root / "research" / "results" / "registry.json"
        self.registry = {e["path"]: e for e in json.loads(reg.read_text(encoding="utf-8"))["files"]} if reg.exists() else {}

    def tracks(self) -> list[str]:
        return list(self.tables)

    def title(self, track: str) -> str:
        return self.TITLES.get(track, track)

    def markdown(self, track: str) -> str:
        """The track's table, as in ``benchmarks/LEADERBOARD.md`` (the physics oracle row included)."""
        return self.gen.render_table(self.tables[track])

    def row_labels(self, track: str) -> list[str]:
        out = []
        for i, r in enumerate(self.tables[track]["rows"], 1):
            rank = str(r.get("rank", i))
            out.append(f"{rank}. {r['label']}" if rank.isdigit() else f"({rank}) {r['label']}")
        return out

    @staticmethod
    def _file(spec: str | dict) -> str:
        return spec if isinstance(spec, str) else spec["file"]

    def scores(self, track: str, row: int) -> list[dict]:
        """Per-policy true and imagined scores for every result file behind a row."""
        out = []
        for spec in self.tables[track]["rows"][row]["files"]:
            for s in self.gen.load_scores(spec):
                out.append({"file": self._file(spec), "policy": s["policy"], "physics": round(float(s["gt"]), 4),
                            "world model": round(float(s["wm"]), 4),
                            "gap": round(float(s["wm"]) - float(s["gt"]), 4)})
        return out

    def notebook(self, path: str) -> str | None:
        """The run notebook of a result file, from the results registry (None if it has no Kaggle run)."""
        run = (self.registry.get(path) or {}).get("run")
        if not run:
            return None
        hits = sorted((self.root / "research" / "notebooks" / "runs").glob(f"kaggle_run{run}_*.ipynb"))
        return hits[0].relative_to(self.root).as_posix() if hits else None

    def links(self, track: str, row: int) -> str:
        """Markdown links to the row's result files and their run notebooks on GitHub."""
        lines = []
        for spec in self.tables[track]["rows"][row]["files"]:
            path = self._file(spec)
            key = f" (`{spec['key']}`)" if isinstance(spec, dict) and spec.get("key") else ""
            nb = self.notebook(path)
            nb_link = f" · [run notebook]({BLOB}/{nb})" if nb else ""
            lines.append(f"- [`{path}`]({BLOB}/research/results/{path}){key}{nb_link}")
        return "\n".join(lines)

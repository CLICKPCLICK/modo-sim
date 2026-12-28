# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Size limits for tracked files, so the repository stays small and fast to clone (issue #459).

    python scripts/check_file_sizes.py           # exit 1 and list every file over its limit
    python scripts/check_file_sizes.py --report  # also print the largest files per kind

Limits per kind of file (``LIMITS_KB``): result JSONs under ``research/results/``, images and videos, meshes, and
every other file. Notebooks must be committed with their outputs stripped (every code cell's ``outputs`` empty);
their size is limited too. A few known large files are allowed in ``ALLOWED`` with a reason and the size they may
not grow beyond. Large outputs belong in a dataset repository (for example on the Hugging Face Hub), with only
their hash and link in this repository; see "Large files" in CONTRIBUTING.md.

The check reads the files git tracks (``git ls-files``), or walks the tree outside a git checkout.
``tests/test_file_sizes.py`` runs it, so CI fails when a commit crosses a limit.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

IMAGE = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".mp4", ".webm")
MESH = (".stl", ".ply", ".obj")
LIMITS_KB = {
    "result": 256,     # research/results/**.json: the largest today is about 170 KB
    "notebook": 64,    # *.ipynb, outputs stripped: the largest today is about 21 KB
    "image": 512,      # figures, GIFs and short videos
    "mesh": 512,       # robot and scene meshes
    "other": 1024,     # anything else (the same limit as the pre-commit large-file hook)
}
# path -> (largest allowed size in KB, reason). Remove an entry when the file shrinks below its kind's limit.
ALLOWED: dict[str, tuple[int, str]] = {
    "research/results/push_t/world_model_v0_rollouts.gif": (1100, "rollout animation shown in the results docs"),
    "docs/assets/modo_three_tasks.gif": (800, "README animation of the three main tasks"),
    "research/scenes/push_t_real_t.ply": (700, "Gaussian-splat scene of the real T block"),
    "research/results/real/real_pusht_track_heldout_big_mix20_s0_kaggle_run102c.json": (330, "per-window scores of the full held-out real Push-T track (run 102c), kept as written by the run"),
    "research/results/real/real_pusht_track_heldout_big_mix20_s1_kaggle_run102c.json": (330, "per-window scores of the full held-out real Push-T track (run 102c), kept as written by the run"),
    "research/results/real/real_pusht_track_heldout_big_mix20_s2_kaggle_run102c.json": (330, "per-window scores of the full held-out real Push-T track (run 102c), kept as written by the run"),
    "research/results/real/real_pusht_track_heldout_kit_kaggle_run102c.json": (330, "per-window scores of the full held-out real Push-T track (run 102c), kept as written by the run"),
}
SKIP_DIRS = {".git", "__pycache__", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".venv", "node_modules"}


def kind(path: str) -> str:
    p = path.lower()
    if p.startswith("research/results/") and p.endswith(".json"):
        return "result"
    if p.endswith(".ipynb"):
        return "notebook"
    if p.endswith(IMAGE):
        return "image"
    if p.endswith(MESH):
        return "mesh"
    return "other"


def tracked_files(root: Path = ROOT) -> list[str]:
    """Paths relative to ``root``, as git tracks them (a walk of the tree if git is not available)."""
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True).stdout
        return sorted(p for p in out.decode("utf-8").split("\0") if p)
    except (OSError, subprocess.CalledProcessError):
        return sorted(p.relative_to(root).as_posix() for p in root.rglob("*")
                      if p.is_file() and not SKIP_DIRS.intersection(p.relative_to(root).parts))


def notebook_outputs(path: Path) -> int:
    """Number of code cells with stored outputs (0 for a stripped notebook)."""
    nb = json.loads(path.read_text(encoding="utf-8"))
    return sum(1 for c in nb.get("cells", []) if c.get("cell_type") == "code" and c.get("outputs"))


def problems(root: Path = ROOT, files: list[str] | None = None) -> list[str]:
    found = []
    for rel in tracked_files(root) if files is None else files:
        path = root / rel
        if not path.is_file():   # deleted in the working tree but still in the index
            continue
        kb = path.stat().st_size / 1024
        k = kind(rel)
        limit, why = ALLOWED.get(rel, (LIMITS_KB[k], ""))
        if kb > limit:
            found.append(f"{rel}: {kb:.0f} KB is over the {k} limit of {limit} KB"
                         + (f" (allowed up to {limit} KB: {why})" if why else ""))
        if k == "notebook":
            try:
                n = notebook_outputs(path)
            except (json.JSONDecodeError, UnicodeDecodeError):
                found.append(f"{rel}: not a valid notebook")
                continue
            if n:
                found.append(f"{rel}: {n} code cell(s) have stored outputs; clear them before committing "
                             "(jupyter nbconvert --clear-output --inplace NOTEBOOK)")
    return found


def stale_allowances(root: Path = ROOT) -> list[str]:
    """Allow-list entries that are missing or already under their kind's limit."""
    out = []
    for rel in ALLOWED:
        p = root / rel
        if not p.is_file():
            out.append(f"{rel}: in ALLOWED but not in the repository")
        elif p.stat().st_size / 1024 <= LIMITS_KB[kind(rel)]:
            out.append(f"{rel}: in ALLOWED but under the {kind(rel)} limit; remove the entry")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--report", action="store_true", help="Also print the three largest files of each kind.")
    args = ap.parse_args(argv)
    if args.report:
        by_kind: dict[str, list[tuple[float, str]]] = {}
        for rel in tracked_files():
            if (ROOT / rel).is_file():
                by_kind.setdefault(kind(rel), []).append(((ROOT / rel).stat().st_size / 1024, rel))
        for k, rows in sorted(by_kind.items()):
            rows.sort(reverse=True)
            print(f"{k} (limit {LIMITS_KB[k]} KB, {len(rows)} files): "
                  + ", ".join(f"{r} {kb:.0f} KB" for kb, r in rows[:3]))
    found = problems() + stale_allowances()
    for line in found:
        print(line)
    print(f"{len(found)} file size problem(s)")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())

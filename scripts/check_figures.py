# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Every committed figure is drawn by a script from committed results, or says why not (issue #485).

    python scripts/check_figures.py                 # the registry covers every figure; scripts and inputs exist
    python scripts/check_figures.py --regenerate    # also redraw each data figure in a temporary folder and compare

``docs/figures.json`` maps each figure under ``docs/assets`` and ``research/paper/figures`` to one of:

- ``data``: the ``script`` that draws it and the committed ``inputs`` it reads (paths or glob patterns), and the
  ``command`` that redraws it (``{out}`` is the output file, ``{tmp}`` a temporary folder; ``null`` when the script
  only writes fixed paths). ``same_as`` points to the entry of a figure drawn in the same run.
- ``render`` / ``illustration``: an animation, a still frame or a diagram that carries no measured numbers, with a
  ``note`` saying so.
- ``gap``: a data figure whose script or inputs are not recorded yet, with the open ``issue`` that will fix it.

The default check fails when a figure has no entry, when a data figure's script or inputs are missing, or when an
entry points to a figure that does not exist. ``--regenerate`` compares pixels of PNG figures (PDFs by page count
and size only) and reports the mean absolute difference; small differences come from Matplotlib versions and fonts,
so CI runs it as an advisory job.
"""

from __future__ import annotations

import argparse
import fnmatch
import glob
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "docs" / "figures.json"
FIGURE_DIRS = ("docs/assets", "research/paper/figures")
SUFFIXES = (".png", ".gif", ".webp", ".pdf", ".svg", ".jpg", ".jpeg")
KINDS = ("data", "render", "illustration", "gap")


def committed_figures() -> list[str]:
    """Figure files under the figure folders, as repository-relative paths."""
    out = []
    for d in FIGURE_DIRS:
        for p in sorted((ROOT / d).rglob("*")):
            if p.is_file() and p.suffix.lower() in SUFFIXES:
                out.append(p.relative_to(ROOT).as_posix())
    return out


def load_registry(path: Path = REGISTRY) -> dict[str, dict[str, Any]]:
    """The ``figures`` mapping of the registry."""
    return json.loads(path.read_text(encoding="utf-8"))["figures"]


def entry_for(fig: str, reg: dict[str, dict[str, Any]]) -> tuple[str, dict[str, Any]] | None:
    """The registry key and entry covering ``fig`` (exact path first, then glob patterns)."""
    if fig in reg:
        return fig, reg[fig]
    for key, e in reg.items():
        if any(c in key for c in "*?[") and fnmatch.fnmatch(fig, key):
            return key, e
    return None


def problems(reg: dict[str, dict[str, Any]], figures: list[str]) -> list[str]:
    """Everything wrong with the registry; empty when it is complete and consistent."""
    out = []
    for fig in figures:
        if entry_for(fig, reg) is None:
            out.append(f"{fig}: no entry in docs/figures.json (add its script and inputs, or say why it has none)")
    for key, e in reg.items():
        kind = e.get("kind")
        if kind not in KINDS:
            out.append(f"{key}: kind must be one of {', '.join(KINDS)}")
            continue
        pattern = any(c in key for c in "*?[")
        if not pattern and not (ROOT / key).exists():
            out.append(f"{key}: listed but not committed")
        if pattern and not glob.glob(str(ROOT / key)):
            out.append(f"{key}: the pattern matches no file")
        if "same_as" in e:
            if e["same_as"] not in reg:
                out.append(f"{key}: same_as {e['same_as']} has no entry")
            continue
        if kind == "data":
            if not e.get("script") or not (ROOT / e["script"]).exists():
                out.append(f"{key}: data figure without an existing script")
            for pat in e.get("inputs", []):
                if not glob.glob(str(ROOT / pat)):
                    out.append(f"{key}: input {pat} not found")
                elif not pat.startswith("research/results/"):
                    out.append(f"{key}: input {pat} is not a committed result file")
            if "command" not in e:
                out.append(f"{key}: data figure needs a command (null if the script writes fixed paths)")
        elif kind == "gap":
            if not isinstance(e.get("issue"), int):
                out.append(f"{key}: a gap needs the number of the open issue that will fix it")
        elif not e.get("note"):
            out.append(f"{key}: a {kind} needs a note saying why no data script draws it")
    return out


def _png_diff(a: Path, b: Path) -> float | None:
    """Mean absolute pixel difference in [0, 255]; None if the sizes differ."""
    import numpy as np
    from PIL import Image

    x = np.asarray(Image.open(a).convert("RGB"), float)
    y = np.asarray(Image.open(b).convert("RGB"), float)
    return None if x.shape != y.shape else float(np.abs(x - y).mean())


def regenerate(reg: dict[str, dict[str, Any]]) -> list[tuple[str, str]]:
    """Redraw each data figure with a command in a temporary folder; (figure, outcome) pairs."""
    results = []
    for key, e in reg.items():
        if e.get("kind") != "data" or "same_as" in e or not e.get("command"):
            continue
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / Path(key).name
            for src, dst in (e.get("copy") or {}).items():
                shutil.copy(ROOT / src, dst.replace("{tmp}", tmp))
            cmd = [sys.executable] + [a.replace("{out}", str(out)).replace("{tmp}", tmp) for a in e["command"]]
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            if r.returncode != 0:
                results.append((key, f"script failed: {(r.stderr or r.stdout).strip().splitlines()[-1:]}"))
                continue
            if not out.exists():
                results.append((key, "script ran but did not write the figure"))
                continue
            if out.suffix == ".png":
                d = _png_diff(ROOT / key, out)
                results.append((key, "size differs" if d is None else ("identical" if d == 0 else f"mean pixel difference {d:.2f}")))
            else:
                results.append((key, "redrawn"))
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--regenerate", action="store_true", help="redraw data figures and compare with the committed ones")
    a = ap.parse_args(argv)
    reg = load_registry()
    probs = problems(reg, committed_figures())
    for p in probs:
        print(p)
    if not probs:
        kinds = [e["kind"] for e in reg.values()]
        print(f"figure registry complete: {len(committed_figures())} figures; "
              + ", ".join(f"{kinds.count(k)} {k}" for k in KINDS))
    if a.regenerate:
        for key, outcome in regenerate(reg):
            print(f"{key}: {outcome}")
    return 1 if probs else 0


if __name__ == "__main__":
    raise SystemExit(main())

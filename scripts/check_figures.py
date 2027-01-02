# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Check the figure registry and the alt text of images in the docs (issues #485 and #649).

    python scripts/check_figures.py                 # figures are registered and docs images have useful alt text
    python scripts/check_figures.py --regenerate    # also redraw each data figure in a temporary folder and compare

``docs/figures.json`` maps each figure under ``docs/assets`` and ``research/paper/figures`` to one of:

- ``data``: the ``script`` that draws it and the committed ``inputs`` it reads (paths or glob patterns), and the
  ``command`` that redraws it (``{out}`` is the output file, ``{tmp}`` a temporary folder; ``null`` when the script
  only writes fixed paths). ``same_as`` points to the entry of a figure drawn in the same run.
- ``render`` / ``illustration``: an animation, a still frame or a diagram that carries no measured numbers, with a
  ``note`` saying so.
- ``gap``: a data figure whose script or inputs are not recorded yet, with the open ``issue`` that will fix it.

The default check fails when a figure has no entry, when a data figure's script or inputs are missing, when an
entry points to a figure that does not exist, or when a Markdown image or HTML ``<img>`` in ``README.md`` or
``docs/`` has missing, empty or filename-only alt text. ``--regenerate`` compares pixels of PNG figures (PDFs by
page count and size only) and reports the mean absolute difference; small differences come from Matplotlib
versions and fonts, so CI runs it as an advisory job.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import fnmatch
import glob
from html.parser import HTMLParser
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "docs" / "figures.json"
FIGURE_DIRS = ("docs/assets", "research/paper/figures")
SUFFIXES = (".png", ".gif", ".webp", ".pdf", ".svg", ".jpg", ".jpeg")
KINDS = ("data", "render", "illustration", "gap")
DOC_SUFFIXES = (".md", ".markdown")


@dataclass(frozen=True)
class DocImage:
    """An image reference found in a Markdown document."""

    line: int
    column: int
    alt: str | None
    src: str | None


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


def _is_escaped(text: str, index: int) -> bool:
    """Whether the character at ``index`` is preceded by an odd number of backslashes."""
    backslashes = 0
    index -= 1
    while index >= 0 and text[index] == "\\":
        backslashes += 1
        index -= 1
    return backslashes % 2 == 1


def _mask_fenced_code(text: str) -> str:
    """Blank fenced code blocks while preserving offsets and line numbers."""
    opening = re.compile(r"^[ \t]*(?:>[ \t]*)*(`{3,}|~{3,})")
    closing = re.compile(r"^[ \t]*(?:>[ \t]*)*(`{3,}|~{3,})[ \t]*$")
    fence: tuple[str, int] | None = None
    out = []
    for line in text.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        ending = line[len(body):]
        if fence is not None:
            match = closing.match(body)
            if match and match.group(1)[0] == fence[0] and len(match.group(1)) >= fence[1]:
                fence = None
            out.append(" " * len(body) + ending)
            continue
        match = opening.match(body)
        if match:
            fence = (match.group(1)[0], len(match.group(1)))
            out.append(" " * len(body) + ending)
        else:
            out.append(line)
    return "".join(out)


def _mask_inline_code(text: str) -> str:
    """Blank inline code spans while preserving offsets and line numbers."""
    chars = list(text)
    n = len(text)
    i = 0
    while i < n:
        if text[i] != "`" or _is_escaped(text, i):
            i += 1
            continue
        run_end = i + 1
        while run_end < n and text[run_end] == "`":
            run_end += 1
        run = run_end - i
        search = run_end
        close = -1
        while (found := text.find("`" * run, search)) >= 0:
            found_end = found + run
            if (found == 0 or text[found - 1] != "`") and (found_end == n or text[found_end] != "`"):
                close = found
                break
            search = found_end
        if close < 0:
            i = run_end
            continue
        for index in range(i, close + run):
            if chars[index] not in "\r\n":
                chars[index] = " "
        i = close + run
    return "".join(chars)


def _masked_code(text: str) -> str:
    return _mask_inline_code(_mask_fenced_code(text))


def _normalize_label(label: str) -> str:
    return " ".join(label.split()).casefold()


def _reference_destinations(masked: str) -> dict[str, str]:
    """Link destinations keyed by normalized reference label."""
    lines = masked.splitlines()
    destinations: dict[str, str] = {}
    pattern = re.compile(r"^[ \t]{0,3}\[([^\]\n]+)\]:[ \t]*(.*)$")
    i = 0
    while i < len(lines):
        match = pattern.match(lines[i])
        if not match:
            i += 1
            continue
        label = _normalize_label(match.group(1))
        rest = match.group(2).strip()
        if not rest and i + 1 < len(lines):
            i += 1
            rest = lines[i].strip()
        if rest.startswith("<"):
            end = rest.find(">", 1)
            destination = rest[1:end] if end >= 0 else ""
        else:
            destination = rest.split(None, 1)[0] if rest else ""
        destinations.setdefault(label, destination)
        i += 1
    return destinations


def _closing_square(text: str, start: int) -> int | None:
    """Index of the closing bracket for an image description starting at ``start``."""
    depth = 1
    i = start
    while i < len(text):
        if text[i] == "\\":
            i += 2
            continue
        if text[i] == "[":
            depth += 1
        elif text[i] == "]":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return None


def _parse_inline_destination(text: str, open_paren: int) -> tuple[str, int] | None:
    """Destination and index after ``)`` for ``![alt](...)``; ``None`` when it is not an image."""
    n = len(text)
    j = open_paren + 1
    while j < n and text[j].isspace():
        j += 1
    if j >= n:
        return None

    if text[j] == "<":
        j += 1
        destination_start = j
        while j < n:
            if text[j] == "\\":
                j += 2
                continue
            if text[j] == ">":
                destination = text[destination_start:j]
                j += 1
                break
            if text[j] == "\n":
                return None
            j += 1
        else:
            return None
    else:
        destination_start = j
        depth = 0
        while j < n:
            char = text[j]
            if char == "\\":
                j += 2
                continue
            if char == "(":
                depth += 1
            elif char == ")":
                if depth == 0:
                    return text[destination_start:j], j + 1
                depth -= 1
            elif char.isspace() and depth == 0:
                break
            j += 1
        if j >= n:
            return None
        destination = text[destination_start:j]

    while j < n and text[j].isspace():
        j += 1
    if j < n and text[j] == ")":
        return destination, j + 1
    if j >= n or text[j] not in "\"'(":
        return None

    delimiter = ")" if text[j] == "(" else text[j]
    j += 1
    while j < n:
        if text[j] == "\\":
            j += 2
            continue
        if text[j] == delimiter:
            j += 1
            break
        j += 1
    else:
        return None
    while j < n and text[j].isspace():
        j += 1
    return (destination, j + 1) if j < n and text[j] == ")" else None


def _line_column(text: str, index: int) -> tuple[int, int]:
    line = text.count("\n", 0, index) + 1
    last_newline = text.rfind("\n", 0, index)
    return line, index - last_newline


def _markdown_images(text: str) -> list[DocImage]:
    """Inline and reference-style Markdown images outside code spans and fenced blocks."""
    masked = _masked_code(text)
    references = _reference_destinations(masked)
    images = []
    i = 0
    while (start := masked.find("![", i)) >= 0:
        if _is_escaped(masked, start):
            i = start + 2
            continue
        close = _closing_square(masked, start + 2)
        if close is None:
            i = start + 2
            continue
        alt = text[start + 2:close]
        after = close + 1
        destination: str | None = None
        end: int | None = None
        if after < len(masked) and masked[after] == "(":
            parsed = _parse_inline_destination(masked, after)
            if parsed is not None:
                destination, end = parsed
        elif after < len(masked) and masked[after] == "[":
            reference_close = _closing_square(masked, after + 1)
            if reference_close is not None:
                label = text[after + 1:reference_close] or alt
                key = _normalize_label(label)
                if key in references:
                    destination = references[key]
                    end = reference_close + 1
        else:
            key = _normalize_label(alt)
            if key in references:
                destination = references[key]
                end = after
        if end is not None:
            line, column = _line_column(text, start)
            images.append(DocImage(line, column, alt, destination))
            i = end
        else:
            i = start + 2
    return images


class _ImageHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.images: list[DocImage] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "img":
            return
        values: dict[str, str | None] = {}
        for name, value in attrs:
            values.setdefault(name, value)
        line, column = self.getpos()
        self.images.append(DocImage(line, column + 1, values.get("alt"), values.get("src")))


def _html_images(text: str) -> list[DocImage]:
    """HTML ``<img>`` elements outside Markdown code spans and fenced blocks."""
    parser = _ImageHTMLParser()
    parser.feed(_masked_code(text))
    parser.close()
    return parser.images


def _document_images(text: str) -> list[DocImage]:
    return sorted(_markdown_images(text) + _html_images(text), key=lambda image: (image.line, image.column))


def _normalize_name(text: str) -> str:
    return " ".join(unquote(text).split()).casefold()


def _image_names(src: str | None) -> set[str]:
    """Comparable names for an image source: path, basename and basename without its extension."""
    if not src or not src.strip():
        return set()
    raw = src.strip()
    if raw.startswith("<") and raw.endswith(">"):
        raw = raw[1:-1]
    decoded = unquote(raw)
    try:
        parsed = urlsplit(decoded)
        path = parsed.path if parsed.scheme or parsed.netloc else decoded.split("#", 1)[0].split("?", 1)[0]
    except ValueError:
        path = decoded.split("#", 1)[0].split("?", 1)[0]
    path = path.replace("\\", "/")
    names = {decoded, path}
    basename = PurePosixPath(path).name
    if basename:
        names.add(basename)
        stem = PurePosixPath(basename).stem
        if stem:
            names.add(stem)
    return {name for value in names if (name := _normalize_name(value))}


def _alt_text_problem(alt: str | None, src: str | None) -> str | None:
    if alt is None or not _normalize_name(alt):
        return "has missing or empty alt text"
    if _normalize_name(alt) in _image_names(src):
        return "has alt text that just repeats the image file name"
    return None


def image_alt_problems(root: Path = ROOT) -> list[str]:
    """Images in README.md and docs with missing, empty or filename-only alt text."""
    files = []
    readme = root / "README.md"
    if readme.is_file():
        files.append(readme)
    docs = root / "docs"
    if docs.is_dir():
        files.extend(path for path in sorted(docs.rglob("*"))
                     if path.is_file() and path.suffix.lower() in DOC_SUFFIXES)
    found = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(root).as_posix()
        for image in _document_images(text):
            problem = _alt_text_problem(image.alt, image.src)
            if problem is None:
                continue
            source = f" (src={image.src!r})" if image.src else ""
            found.append(f"{rel}:{image.line}:{image.column}: image {problem}{source}")
    return found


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
    alt_probs = image_alt_problems()
    for p in alt_probs:
        print(p)
    if not alt_probs:
        print("image alt text complete: no missing or filename-only alt text")
    if a.regenerate:
        for key, outcome in regenerate(reg):
            print(f"{key}: {outcome}")
    return 1 if probs or alt_probs else 0


if __name__ == "__main__":
    raise SystemExit(main())

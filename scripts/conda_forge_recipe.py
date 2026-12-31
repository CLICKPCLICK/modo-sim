# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Write the conda-forge staged-recipes copy of recipe/recipe.yaml (issue #488). Never uploads or opens a PR.

    python scripts/conda_forge_recipe.py --out staged/recipes/modo-sim/recipe.yaml
    python scripts/conda_forge_recipe.py --sha256 <hash> --out ...    # offline, with a hash you checked

The repository recipe builds the checkout (``source: path: ..``). conda-forge builds from the published sdist,
so this script swaps that source for the PyPI sdist of the recipe's version and its SHA-256. Without
``--sha256`` it asks PyPI's JSON API for the hash; with ``--check-file`` it also hashes a downloaded sdist and
stops if the two differ. The checkout can have entry points that the published version does not (0.10.0 has
no ``modo-calibrate``), so with ``--check-file`` the entry points and their test commands are cut to those in
the sdist's ``pyproject.toml``, and its core dependencies must equal the recipe's. Everything else is copied
unchanged, so CI tests exactly what is submitted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile
import urllib.request

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "recipe" / "recipe.yaml"
PYPI_JSON = "https://pypi.org/pypi/modo-sim/{version}/json"
SDIST_URL = "https://pypi.org/packages/source/m/modo-sim/modo_sim-${{ version }}.tar.gz"
LOCAL_SOURCE = "source:\n  path: ..\n"


def recipe_version(text: str) -> str:
    m = re.search(r'^  version: "([^"]+)"$', text, re.M)
    if not m:
        raise SystemExit("recipe/recipe.yaml has no context version line")
    return m.group(1)


def pypi_sha256(version: str) -> str:
    """The sha256 PyPI lists for the sdist of ``version``."""
    with urllib.request.urlopen(PYPI_JSON.format(version=version), timeout=30) as r:  # noqa: S310 (fixed https url)
        data = json.load(r)
    for f in data["urls"]:
        if f["packagetype"] == "sdist":
            return str(f["digests"]["sha256"])
    raise SystemExit(f"PyPI lists no sdist for modo-sim {version}")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sdist_project(path: Path) -> dict:
    """The ``[project]`` table of the sdist's top-level pyproject.toml."""
    with tarfile.open(path) as tar:
        member = next(m for m in tar.getmembers() if m.name.count("/") == 1 and m.name.endswith("/pyproject.toml"))
        f = tar.extractfile(member)
        assert f is not None
        return dict(tomllib.loads(f.read().decode("utf-8"))["project"])


def keep_scripts(text: str, scripts: set[str]) -> str:
    """Drop entry points, and test lines calling them, whose script is not in ``scripts``."""
    out = []
    for line in text.splitlines(keepends=True):
        m = re.match(r"\s*- ([a-z0-9-]+) = [\w.]+:\w+$", line.rstrip("\n"))
        t = re.match(r"\s*- (modo-[a-z0-9-]+)\b", line)
        name = m.group(1) if m else (t.group(1) if t else None)
        if name is None or name in scripts:
            out.append(line)
    return "".join(out)


def run_requirements(text: str) -> dict[str, str]:
    block = text.split("  run:\n", 1)[1].split("\n\n", 1)[0]
    reqs = {}
    for line in block.splitlines():
        m = re.match(r"\s*- ([A-Za-z0-9_.-]+)\s*(.*)$", line)
        if m and m.group(1) != "python":
            reqs[m.group(1).lower()] = m.group(2).replace(" ", "")
    return reqs


def staged_recipe(text: str, sha256: str) -> str:
    """The recipe with the checkout source replaced by the PyPI sdist and its hash."""
    if not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise SystemExit(f"not a sha256: {sha256!r}")
    if LOCAL_SOURCE not in text:
        raise SystemExit("recipe/recipe.yaml has no 'source: path: ..' block to replace")
    head = [line for line in text.splitlines(keepends=True) if line.startswith("#")]
    body = text[len("".join(head)):]
    body = body.replace(LOCAL_SOURCE, f"source:\n  url: {SDIST_URL}\n  sha256: {sha256}\n")
    return "# conda-forge recipe for modo-sim, written by scripts/conda_forge_recipe.py from recipe/recipe.yaml.\n" + body


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True, help="where to write recipe.yaml")
    ap.add_argument("--sha256", help="sdist hash; default: ask PyPI")
    ap.add_argument("--check-file", type=Path, help="a downloaded sdist whose hash must match")
    a = ap.parse_args(argv)
    text = RECIPE.read_text(encoding="utf-8")
    version = recipe_version(text)
    sha = a.sha256 or pypi_sha256(version)
    if a.check_file is not None:
        if file_sha256(a.check_file) != sha:
            print(f"{a.check_file} does not have sha256 {sha}", file=sys.stderr)
            return 1
        project = sdist_project(a.check_file)
        if project.get("version") != version:
            print(f"sdist is version {project.get('version')}, recipe {version}", file=sys.stderr)
            return 1
        deps = {}
        for d in project["dependencies"]:
            m = re.match(r"([A-Za-z0-9_.-]+)\s*(.*)$", d)
            assert m
            deps[m.group(1).lower()] = m.group(2).replace(" ", "")
        if deps != run_requirements(text):
            print(f"sdist dependencies {deps} differ from the recipe's {run_requirements(text)}", file=sys.stderr)
            return 1
        text = keep_scripts(text, set(project.get("scripts", {})))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(staged_recipe(text, sha), encoding="utf-8")
    print(f"wrote {a.out} for modo-sim {version} (sdist sha256 {sha})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Prepare a release as one reviewed pull request: bump, check, build, smoke-test (issue #450). Never publishes.

    python scripts/release.py 0.11.0 --dry-run     # everything in a temporary copy; the checkout is not touched
    python scripts/release.py 0.11.0               # writes the bumped files into the checkout and dist/

Steps, in the order of the release checklist in ``GOVERNANCE.md``:

1. **Bump** the version everywhere it is written: ``pyproject.toml``, ``modo_sim/__init__.py``,
   ``CITATION.cff`` (``version`` and ``date-released``), ``recipe/recipe.yaml``, and the citations in
   ``README.md``, ``docs/cite.md`` and the status line of ``docs/overview.md``. Version DOIs are not invented:
   the new version's Zenodo DOI is added by hand after the release exists.
2. **Changelog**: ``docs/changelog.md`` must already have an entry ``**X.Y.Z (date)**``.
3. **Checks**: ``scripts/check_citation.py`` on the bumped tree.
4. **Build** the sdist and wheel with ``python -m build`` and check that their names carry the new version.
5. **Smoke test**: install the wheel into a fresh virtual environment and run ``modo-eval --version`` (must
   print the new version) and ``modo-eval list``.

Nothing is uploaded, tagged or pushed: there is no upload code in this script. Publishing stays manual
(``.github/workflows/publish.yml`` on a GitHub release). Exit code 0 when every step passed.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import venv

ROOT = Path(__file__).resolve().parents[1]
VERSION_RE = re.compile(r"^\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?$")
COPY_IGNORE = shutil.ignore_patterns(".git", "dist", "build", "*.egg-info", "__pycache__", ".pytest_cache",
                                     ".mypy_cache", ".ruff_cache", "runs", "data", ".venv", "conda-out")

# (file, pattern, replacement); {old} and {new} are the versions, {date} today's date. A pattern that matches
# nothing is an error, so a file whose layout changed is noticed instead of silently left at the old version.
BUMPS: list[tuple[str, str, str]] = [
    ("pyproject.toml", r'^version = "{old}"$', 'version = "{new}"'),
    ("modo_sim/__init__.py", r'^__version__ = "{old}"$', '__version__ = "{new}"'),
    ("CITATION.cff", r"^version: {old}$", "version: {new}"),
    ("CITATION.cff", r"^date-released: \d{{4}}-\d{{2}}-\d{{2}}$", "date-released: {date}"),
    ("recipe/recipe.yaml", r'^  version: "{old}"$', '  version: "{new}"'),
    ("README.md", r"version = \{{{old}\}}", "version = {{{new}}}"),
    ("docs/cite.md", r"version = \{{{old}\}}", "version = {{{new}}}"),
    ("docs/cite.md", r"\(Version {old}\)", "(Version {new})"),
    ("docs/cite.md", r"Version {old}, ", "Version {new}, "),
    ("docs/overview.md", r"^## Status \(v{old}\)$", "## Status (v{new})"),
]


def current_version(root: Path) -> str:
    m = re.search(r'^version = "([^"]+)"$', (root / "pyproject.toml").read_text(encoding="utf-8"), re.M)
    if not m:
        raise SystemExit("pyproject.toml has no version line")
    return m.group(1)


def bump(root: Path, old: str, new: str, date: str) -> list[str]:
    """Rewrite every version occurrence in ``root``; returns one line per change. Raises on a missing match."""
    changes = []
    for rel, pat, rep in BUMPS:
        path = root / rel
        text = path.read_text(encoding="utf-8")
        rx = re.compile(pat.format(old=re.escape(old)), re.M)
        out, n = rx.subn(rep.format(old=old, new=new, date=date), text)
        if n == 0:
            raise ValueError(f"{rel}: no match for {pat.format(old=old)!r}")
        path.write_text(out, encoding="utf-8")
        changes.append(f"{rel}: {n} change(s)")
    return changes


def changelog_has(root: Path, version: str) -> bool:
    text = (root / "docs" / "changelog.md").read_text(encoding="utf-8")
    return re.search(rf"^\*\*{re.escape(version)} \([^)]+\)\*\*", text, re.M) is not None


def run(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess:
    print("$ " + " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)


def build(root: Path, out: Path) -> list[Path]:
    r = run([sys.executable, "-m", "build", "--outdir", str(out), str(root)], root)
    if r.returncode:
        raise RuntimeError("build failed:\n" + r.stdout[-2000:] + r.stderr[-2000:])
    return sorted(out.iterdir())


def smoke(wheel: Path, version: str, work: Path) -> None:
    env_dir = work / "smoke-venv"
    venv.create(env_dir, with_pip=True)
    py = env_dir / ("Scripts" if sys.platform == "win32" else "bin") / "python"
    r = run([str(py), "-m", "pip", "install", "-q", str(wheel)], work)
    if r.returncode:
        raise RuntimeError("installing the wheel failed:\n" + r.stderr[-2000:])
    r = run([str(py), "-m", "modo_sim.cli", "--version"], work)
    if r.returncode or version not in r.stdout:
        raise RuntimeError(f"modo-eval --version printed {r.stdout.strip()!r}, expected {version}")
    r = run([str(py), "-m", "modo_sim.cli", "list"], work)
    if r.returncode:
        raise RuntimeError("modo-eval list failed:\n" + r.stderr[-2000:])
    # From outside the checkout: build a supported task, run a short oracle evaluation, and verify the
    # result file, so a wheel that lacks a scene, a kit file or the verifier fails here and not for a user.
    r = run([str(py), "-c", "import gymnasium as gym, modo_sim; env = gym.make('ModoPushT-v0', obs_mode='state'); "
             "env.reset(seed=0); env.step(env.action_space.sample()); env.close(); print('env ok')"], work)
    if r.returncode or "env ok" not in r.stdout:
        raise RuntimeError("building ModoPushT-v0 from the wheel failed:\n" + r.stderr[-2000:])
    # modo-eval itself needs the training extras (PyTorch); the CPU build keeps the download small.
    r = run([str(py), "-m", "pip", "install", "-q", f"{wheel}[train]", "--extra-index-url",
             "https://download.pytorch.org/whl/cpu"], work)
    if r.returncode:
        raise RuntimeError("installing the wheel's training extras failed:\n" + r.stderr[-2000:])
    out = work / "smoke_oracle.json"
    r = run([str(py), "-m", "modo_sim.cli", "--world-model", "oracle", "--track", "quick", "--seeds", "2",
             "--quiet", "--out", str(out)], work)
    if r.returncode or not out.exists():
        raise RuntimeError("the oracle smoke evaluation failed:\n" + (r.stdout + r.stderr)[-2000:])
    r = run([str(py), "-m", "modo_sim.cli", "verify", str(out)], work)
    if r.returncode:
        raise RuntimeError("modo-eval verify rejected the smoke result:\n" + (r.stdout + r.stderr)[-2000:])


def prepare(new: str, dry_run: bool, do_build: bool = True, do_smoke: bool = True, root: Path = ROOT,
            date: str | None = None) -> int:
    if not VERSION_RE.match(new):
        print(f"not a version: {new!r} (expected X.Y.Z)")
        return 2
    old = current_version(root)
    if new == old:
        print(f"{new} is already the current version")
        return 2
    date = date or dt.date.today().isoformat()
    with tempfile.TemporaryDirectory(prefix="modo-release-") as tmp:
        work = Path(tmp)
        tree = work / "tree" if dry_run else root
        if dry_run:
            shutil.copytree(root, tree, ignore=COPY_IGNORE)
        print(f"Release {old} -> {new} ({'dry run in a temporary copy' if dry_run else 'in ' + str(root)})")
        problems = []
        if not changelog_has(tree, new):
            problems.append(f"docs/changelog.md has no entry '**{new} (date)**'")
        try:
            for line in bump(tree, old, new, date):
                print("  " + line)
        except ValueError as e:
            problems.append(str(e))
        if not problems:
            r = run([sys.executable, "scripts/check_citation.py"], tree)
            if r.returncode:
                problems.append("check_citation.py: " + (r.stdout + r.stderr).strip()[-1500:])
        if not problems and do_build:
            out = work / "dist" if dry_run else root / "dist"
            out.mkdir(parents=True, exist_ok=True)
            files = build(tree, out)
            names = [f.name for f in files]
            print("  built: " + ", ".join(names))
            wheels = [f for f in files if f.suffix == ".whl" and f"-{new}-" in f.name]
            if not wheels or not any(n.endswith(f"-{new}.tar.gz") for n in names):
                problems.append(f"build output does not carry version {new}: {names}")
            elif do_smoke:
                smoke(wheels[0], new, work)
                print("  smoke test passed: modo-eval --version and modo-eval list")
        if problems:
            print("NOT READY:\n" + "\n".join("  - " + p for p in problems))
            return 1
    print("Ready. Nothing was uploaded, tagged or pushed. Next: commit, open the release PR, and after the GitHub "
          "release add the new version's Zenodo DOI to CITATION.cff, README.md and docs/cite.md.")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("version", help="new version, e.g. 0.11.0")
    p.add_argument("--dry-run", action="store_true", help="work in a temporary copy; leave the checkout unchanged")
    p.add_argument("--no-build", action="store_true", help="skip the sdist/wheel build and the smoke test")
    p.add_argument("--no-smoke", action="store_true", help="build, but skip installing the wheel")
    p.add_argument("--date", default=None, help="release date for CITATION.cff (default today, YYYY-MM-DD)")
    a = p.parse_args(argv)
    return prepare(a.version, a.dry_run, not a.no_build, not (a.no_build or a.no_smoke), date=a.date)


if __name__ == "__main__":
    sys.exit(main())

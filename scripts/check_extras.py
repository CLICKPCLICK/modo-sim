# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Check the core install and each optional extra of modo-sim (issue #443).

    python scripts/check_extras.py --core          # core modules import without any optional package
    python scripts/check_extras.py --extra train   # every package of the extra imports (and pins hold)
    python scripts/check_extras.py --list          # the extras and their packages, from pyproject.toml

The extras are read from ``[project.optional-dependencies]`` in pyproject.toml; ``IMPORT_NAME`` maps each
distribution to the module it installs. ``.github/workflows/extras.yml`` installs the core package alone and then
each extra in a fresh environment and runs this script; ``tests/test_extras.py`` runs the core check in the test
suite and keeps ``IMPORT_NAME``, ``CORE_MODULES`` and the docs table in step with pyproject.toml.
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]

# distribution name in pyproject.toml -> module it installs
IMPORT_NAME = {
    "gymnasium": "gymnasium", "mujoco": "mujoco", "numpy": "numpy", "pillow": "PIL",
    "nbformat": "nbformat", "pytest": "pytest", "pytest-xdist": "xdist", "pandas": "pandas", "pyarrow": "pyarrow", "scipy": "scipy",
    "onnx": "onnx", "onnxruntime": "onnxruntime", "mujoco-mjx": "mujoco.mjx", "zarr": "zarr", "lmdb": "lmdb",
    "stable-baselines3": "stable_baselines3", "torch": "torch", "huggingface_hub": "huggingface_hub",
    "opencv-python-headless": "cv2",
}
# modules a plain `pip install modo-sim` must import without any extra
CORE_MODULES = (
    "modo_sim", "modo_sim.env", "modo_sim.physics", "modo_sim.render", "modo_sim.vector", "modo_sim.experts",
    "modo_sim.data", "modo_sim.cli", "modo_sim.doctor", "modo_sim.bench.constants", "modo_sim.bench.metrics",
    "modo_sim.bench.verdicts", "modo_sim.bench.splits", "modo_sim.bench.verify",
)
# packages that only an extra installs; none may be imported by CORE_MODULES
HEAVY = ("torch", "huggingface_hub", "stable_baselines3", "onnx", "onnxruntime", "pandas", "pyarrow", "scipy",
         "zarr", "lmdb", "cv2", "jax", "mujoco.mjx", "nbformat", "pytest", "xdist")


def extras() -> dict[str, list[str]]:
    """``{extra: [distribution names]}`` from pyproject.toml (version specifiers removed)."""
    try:
        import tomllib
    except ImportError:   # Python 3.10
        import tomli as tomllib  # type: ignore[no-redef]
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return {name: [_dist(r) for r in reqs] for name, reqs in data["project"]["optional-dependencies"].items()}


def core_dependencies() -> list[str]:
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib  # type: ignore[no-redef]
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return [_dist(r) for r in data["project"]["dependencies"]]


def pins() -> dict[str, dict[str, str]]:
    """``{extra: {distribution: version}}`` for requirements pinned with ``==``."""
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib  # type: ignore[no-redef]
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    out: dict[str, dict[str, str]] = {}
    for name, reqs in data["project"]["optional-dependencies"].items():
        for r in reqs:
            m = re.match(r"\s*([A-Za-z0-9_.\-]+)\s*==\s*([^\s;,]+)", r)
            if m:
                out.setdefault(name, {})[m.group(1).lower()] = m.group(2)
    return out


def _dist(req: str) -> str:
    return re.split(r"[<>=!~;\[\s]", req.strip(), maxsplit=1)[0].lower()


def check_core() -> list[str]:
    """Import the core modules in this process; return the optional packages they pulled in."""
    for m in CORE_MODULES:
        importlib.import_module(m)
    return [h for h in HEAVY if h in sys.modules]


def check_extra(name: str) -> list[str]:
    """Problems with one installed extra: missing packages or a pin that does not hold."""
    problems = []
    for dist in extras()[name]:
        module = IMPORT_NAME[dist]
        try:
            mod = importlib.import_module(module)
        except Exception as e:   # noqa: BLE001 - any import failure is the finding
            problems.append(f"{name}: {dist} (import {module}) failed: {type(e).__name__}: {e}")
            continue
        want = pins().get(name, {}).get(dist)
        if want is not None:
            have = getattr(mod, "__version__", None)
            if have is None:   # mujoco.mjx has no version of its own; ask the installed distribution
                from importlib.metadata import version

                have = version(dist)
            if have != want:
                problems.append(f"{name}: {dist} is {have}, but the extra pins {want}")
    return problems


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--core", action="store_true", help="Check that core modules import no optional package.")
    g.add_argument("--extra", help="Check that every package of this extra imports.")
    g.add_argument("--list", action="store_true", help="Print the extras and their packages.")
    args = p.parse_args(argv)
    if args.list:
        for name, dists in extras().items():
            print(f"{name}: {', '.join(dists)}")
        return 0
    if args.core:
        pulled = check_core()
        if pulled:
            print(f"core modules imported optional packages: {', '.join(pulled)}")
            return 1
        print(f"core OK: {len(CORE_MODULES)} modules import without {', '.join(HEAVY)}")
        return 0
    if args.extra not in extras():
        p.error(f"unknown extra {args.extra!r}; choose from {', '.join(extras())}")
    found = check_extra(args.extra)
    for line in found:
        print(line)
    if not found:
        print(f"extra {args.extra} OK: {', '.join(extras()[args.extra])}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())

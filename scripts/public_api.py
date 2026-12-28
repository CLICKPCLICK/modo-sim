# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The public API of modo-sim as a snapshot, and the rule that it changes only with a changelog entry (issue #487).

    python scripts/public_api.py --check                          # the code matches docs/api-surface.json
    python scripts/public_api.py --write                          # rewrite the snapshot after a deliberate change
    python scripts/public_api.py --require-changelog origin/main  # snapshot changed => docs/changelog.md changed

The public API is the ``__all__`` of the modules in ``PUBLIC_MODULES``. For each name the snapshot records its kind
and its call signature (for a class, the constructor and the public methods). ``tests/test_public_api.py`` runs
``--check``; the API workflow runs ``--require-changelog`` against the pull request's base branch. The policy
(what is stable, how a change is deprecated) is in docs/api.md.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))   # describe this checkout's code, not another installed copy
SNAPSHOT = ROOT / "docs" / "api-surface.json"
CHANGELOG = "docs/changelog.md"
PUBLIC_MODULES = (
    "modo_sim",
    "modo_sim.env",
    "modo_sim.vector",
    "modo_sim.experts",
    "modo_sim.data",
    "modo_sim.seeding",
    "modo_sim.deprecation",
    "modo_sim.bench.world_model_api",
    "modo_sim.bench.metrics",
)


def _signature(obj: Any) -> str:
    """Parameter names, kinds and defaults; annotations are left out because their text differs across Python
    versions (the snapshot must be the same on every Python CI tests)."""
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return "(...)"
    params = [p.replace(annotation=inspect.Parameter.empty) for p in sig.parameters.values()]
    return str(sig.replace(parameters=params, return_annotation=inspect.Signature.empty))


def describe(obj: Any) -> dict[str, Any]:
    if inspect.isclass(obj):
        methods = {n: _signature(m) for n, m in sorted(vars(obj).items())
                   if not n.startswith("_") and (inspect.isfunction(m) or isinstance(m, (classmethod, staticmethod)))}
        props = sorted(n for n, m in vars(obj).items() if not n.startswith("_") and isinstance(m, property))
        out: dict[str, Any] = {"kind": "class", "init": _signature(obj.__init__) if "__init__" in vars(obj) else
                               "(inherited)", "methods": methods}
        if props:
            out["properties"] = props
        return out
    if callable(obj):
        return {"kind": "function", "signature": _signature(obj)}
    if inspect.ismodule(obj):
        return {"kind": "module"}
    return {"kind": "constant", "type": type(obj).__name__}


def surface() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for name in PUBLIC_MODULES:
        mod = importlib.import_module(name)
        names = getattr(mod, "__all__", None)
        if names is None:
            raise SystemExit(f"{name} has no __all__; every public module lists its public names")
        missing = [n for n in names if not hasattr(mod, n)]
        if missing:
            raise SystemExit(f"{name}.__all__ lists names the module does not define: {missing}")
        out[name] = {n: describe(getattr(mod, n)) for n in sorted(names) if n != "__version__"}
    return out


def render() -> str:
    return json.dumps(surface(), indent=1, sort_keys=True) + "\n"


def changed_files(base: str) -> set[str]:
    out = subprocess.run(["git", "diff", "--name-only", f"{base}...HEAD"], cwd=ROOT, capture_output=True,
                         text=True, check=True).stdout
    return {line.strip() for line in out.splitlines() if line.strip()}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true", help="Exit 1 if the code differs from the snapshot.")
    g.add_argument("--write", action="store_true", help="Rewrite docs/api-surface.json from the code.")
    g.add_argument("--require-changelog", metavar="BASE",
                   help="Exit 1 if the snapshot changed since BASE (a git ref) without a change to docs/changelog.md.")
    args = p.parse_args(argv)
    if args.write:
        SNAPSHOT.write_text(render(), encoding="utf-8")
        print(f"wrote {SNAPSHOT}; describe the change in {CHANGELOG}")
        return 0
    if args.check:
        current = SNAPSHOT.read_text(encoding="utf-8") if SNAPSHOT.exists() else ""
        if current != render():
            print("The public API differs from docs/api-surface.json. If the change is deliberate, run "
                  f"python scripts/public_api.py --write and describe it in {CHANGELOG} (deprecate before "
                  "removing; see docs/api.md).", file=sys.stderr)
            return 1
        print("public API matches docs/api-surface.json")
        return 0
    files = changed_files(args.require_changelog)
    if "docs/api-surface.json" in files and CHANGELOG not in files:
        print(f"docs/api-surface.json changed since {args.require_changelog} but {CHANGELOG} did not: "
              "add a changelog entry for the public API change.", file=sys.stderr)
        return 1
    print("public API change has a changelog entry" if "docs/api-surface.json" in files else "public API unchanged")
    return 0


if __name__ == "__main__":
    sys.exit(main())

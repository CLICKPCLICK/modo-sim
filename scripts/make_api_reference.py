# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""API reference pages generated from docstrings, and a docstring coverage check (issue #445).

    python scripts/make_api_reference.py            # write docs/reference/api.md
    python scripts/make_api_reference.py --check    # the page is up to date and every public name has a docstring

The reference covers the public API: the ``__all__`` of the modules in ``scripts/public_api.py``'s
``PUBLIC_MODULES``. For each name it shows the call signature and the docstring; for a class, also its public
methods and properties. Only the standard library is used, so the page builds wherever modo-sim imports.
``tests/test_api_reference.py`` runs ``--check`` in CI.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from public_api import PUBLIC_MODULES  # noqa: E402

PAGE = ROOT / "docs" / "reference" / "api.md"


def _sig(obj: Any) -> str:
    """The call signature without annotations, so the page is the same on every Python version."""
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return "(...)"
    params = [p.replace(annotation=inspect.Parameter.empty) for p in sig.parameters.values()]
    return str(sig.replace(parameters=params, return_annotation=inspect.Signature.empty))


def _doc(obj: Any) -> str:
    """The object's own docstring, dedented; empty if it has none (inherited docstrings do not count)."""
    raw = obj.__doc__ if (inspect.isclass(obj) or callable(obj)) else None
    if inspect.isclass(obj) and "__doc__" not in vars(obj):
        raw = None
    return inspect.cleandoc(raw) if raw else ""


def public_names() -> list[tuple[str, str, Any]]:
    """(module, name, object) for every public name, in module order then name order."""
    out = []
    for mod_name in PUBLIC_MODULES:
        mod = importlib.import_module(mod_name)
        for name in sorted(getattr(mod, "__all__", [])):
            out.append((mod_name, name, getattr(mod, name)))
    return out


def missing_docstrings() -> list[str]:
    """Public functions and classes (and public methods of public classes) without a docstring of their own."""
    missing = []
    seen: set[int] = set()
    for mod_name, name, obj in public_names():
        if not (inspect.isclass(obj) or inspect.isfunction(obj)) or id(obj) in seen:
            continue
        seen.add(id(obj))
        if not _doc(obj):
            missing.append(f"{mod_name}.{name}")
        if inspect.isclass(obj):
            for m_name, m in sorted(vars(obj).items()):
                f = m.__func__ if isinstance(m, (classmethod, staticmethod)) else m
                if not m_name.startswith("_") and inspect.isfunction(f) and not inspect.getdoc(f):
                    missing.append(f"{mod_name}.{name}.{m_name}")
    return missing


def _block(text: str) -> str:
    return text + "\n\n" if text else "*No docstring.*\n\n"


def render() -> str:
    lines = ["# API reference\n",
             "Generated from docstrings by `python scripts/make_api_reference.py`; do not edit by hand. "
             "It covers the public API described in [Public API](../api.md). Signatures leave out type "
             "annotations.\n"]
    current = None
    seen: dict[int, str] = {}
    for mod_name, name, obj in public_names():
        if mod_name != current:
            current = mod_name
            lines.append(f"## `{mod_name}`\n")
        if id(obj) in seen and (inspect.isclass(obj) or inspect.isfunction(obj)):
            lines.append(f"### `{mod_name}.{name}`\n\nThe same object as `{seen[id(obj)]}`.\n")
            continue
        if inspect.isclass(obj) or inspect.isfunction(obj):
            seen[id(obj)] = f"{mod_name}.{name}"
        if inspect.isclass(obj):
            init = _sig(obj)
            lines.append(f"### class `{name}{init}`\n\n" + _block(_doc(obj)).rstrip("\n") + "\n")
            for m_name, m in sorted(vars(obj).items()):
                if m_name.startswith("_"):
                    continue
                f = m.__func__ if isinstance(m, (classmethod, staticmethod)) else m
                if isinstance(m, property):
                    d = inspect.getdoc(m) or ""
                    lines.append(f"#### property `{name}.{m_name}`\n\n" + _block(d).rstrip("\n") + "\n")
                elif inspect.isfunction(f):
                    kind = "classmethod " if isinstance(m, classmethod) else ("staticmethod " if isinstance(m, staticmethod) else "")
                    lines.append(f"#### {kind}`{name}.{m_name}{_sig(f)}`\n\n" + _block(inspect.getdoc(f) or "").rstrip("\n") + "\n")
        elif inspect.isfunction(obj) or callable(obj):
            lines.append(f"### `{name}{_sig(obj)}`\n\n" + _block(_doc(obj)).rstrip("\n") + "\n")
        else:
            lines.append(f"### `{name}`\n\nValue: `{obj!r}`\n" if isinstance(obj, (str, int, float, tuple)) and len(repr(obj)) < 120
                         else f"### `{name}`\n\nA `{type(obj).__name__}`.\n")
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="fail if the page is stale or a public name lacks a docstring")
    a = ap.parse_args(argv)
    page = render()
    if not a.check:
        PAGE.parent.mkdir(parents=True, exist_ok=True)
        PAGE.write_text(page, encoding="utf-8")
        print(f"wrote {PAGE.relative_to(ROOT)}")
    ok = True
    miss = missing_docstrings()
    if miss:
        ok = False
        print(f"{len(miss)} public name(s) without a docstring:\n  " + "\n  ".join(miss))
    if a.check and (not PAGE.exists() or PAGE.read_text(encoding="utf-8") != page):
        ok = False
        print("docs/reference/api.md is stale; run python scripts/make_api_reference.py")
    if ok:
        print("API reference up to date; every public name has a docstring")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

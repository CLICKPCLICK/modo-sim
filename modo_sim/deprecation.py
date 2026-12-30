# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Deprecating parts of the public API (issue #487). The policy is in ``docs/api.md``.

    from modo_sim.deprecation import deprecated, moved_attributes, warn_deprecated

    @deprecated(since="0.9.0", new="modo_sim.bench.metrics.mmrv", removal="0.11.0")
    def old_mmrv(true, pred): ...

    # in a module whose names moved elsewhere:
    __getattr__ = moved_attributes(__name__, {"OldName": "modo_sim.somewhere.NewName"}, since="0.9.0")

Every helper raises a ``DeprecationWarning`` that names what is deprecated, since which release, what to use
instead and (when known) the release that removes it. Python shows these warnings by default only for code run
from ``__main__``; run tests with ``-W error::DeprecationWarning`` to catch every use.
"""

from __future__ import annotations

from collections.abc import Callable
import functools
import importlib
from typing import Any, TypeVar
import warnings

__all__ = ["deprecated", "deprecation_message", "moved_attributes", "warn_deprecated"]

F = TypeVar("F", bound=Callable[..., Any])


def deprecation_message(old: str, *, since: str, new: str | None = None, removal: str | None = None) -> str:
    """The standard text of a deprecation warning: what is deprecated, since when, what to use, and when it goes."""
    msg = f"{old} is deprecated since modo-sim {since}"
    if new:
        msg += f"; use {new} instead"
    if removal:
        msg += f". It will be removed in modo-sim {removal}"
    return msg


def warn_deprecated(old: str, *, since: str, new: str | None = None, removal: str | None = None,
                    stacklevel: int = 2) -> None:
    """Raise the ``DeprecationWarning`` for ``old`` at the caller of the function that calls this."""
    warnings.warn(deprecation_message(old, since=since, new=new, removal=removal), DeprecationWarning,
                  stacklevel=stacklevel + 1)


def deprecated(*, since: str, new: str | None = None, removal: str | None = None) -> Callable[[F], F]:
    """Decorator for a deprecated function or class: warns on every call (for a class, on construction)."""
    def wrap(obj: F) -> F:
        name = f"{obj.__module__}.{obj.__qualname__}"
        if isinstance(obj, type):
            init = obj.__init__   # type: ignore[misc]

            @functools.wraps(init)
            def __init__(self, *args, **kwargs):
                warn_deprecated(name, since=since, new=new, removal=removal)
                init(self, *args, **kwargs)
            obj.__init__ = __init__   # type: ignore[misc]
            obj.__deprecated__ = deprecation_message(name, since=since, new=new, removal=removal)  # type: ignore
            return obj

        @functools.wraps(obj)
        def inner(*args, **kwargs):
            warn_deprecated(name, since=since, new=new, removal=removal)
            return obj(*args, **kwargs)
        inner.__deprecated__ = deprecation_message(name, since=since, new=new, removal=removal)  # type: ignore
        return inner  # type: ignore[return-value]
    return wrap


def moved_attributes(module: str, moved: dict[str, str], *, since: str, removal: str | None = None
                     ) -> Callable[[str], Any]:
    """A module ``__getattr__`` that serves names which moved, with a warning: ``{"Old": "pkg.mod.New"}``."""
    def __getattr__(name: str) -> Any:
        if name in moved:
            target = moved[name]
            warn_deprecated(f"{module}.{name}", since=since, new=target, removal=removal)
            mod, _, attr = target.rpartition(".")
            return getattr(importlib.import_module(mod), attr)
        raise AttributeError(f"module {module!r} has no attribute {name!r}")
    return __getattr__

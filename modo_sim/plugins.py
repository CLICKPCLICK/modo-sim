# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""World models and environments from other packages, found through entry points (issue #481).

An outside package registers its model or task in its own ``pyproject.toml``, with no change to Modo::

    [project.entry-points."modo_sim.world_models"]
    my-model = "my_package.models:MyWorldModel"     # a class (or factory) with reset, step, context, name

    [project.entry-points."modo_sim.envs"]
    "MyPushTask-v0" = "my_package.envs:MyPushEnv"    # a Gymnasium environment class

After ``pip install my-package``:

* ``modo-eval list`` shows both under "Plugins";
* ``modo-eval --world-model plugin:my-model`` (or just ``--world-model my-model``) scores the model; it is
  loaded and checked like a ``package.module:Class`` model, so the same rules apply (no privileged states);
* ``gym.make("MyPushTask-v0")`` works once ``modo_sim`` is imported: each ``modo_sim.envs`` entry is
  registered with Gymnasium under its entry-point name. A name that is already registered is left alone, so a
  plugin cannot replace a built-in task.

A plugin that fails to import is reported by ``modo-eval list`` and never stops Modo from starting.
"""

from __future__ import annotations

from importlib.metadata import EntryPoint, entry_points
from typing import Any

WORLD_MODEL_GROUP = "modo_sim.world_models"
ENV_GROUP = "modo_sim.envs"
PREFIX = "plugin:"


def _group(name: str) -> dict[str, EntryPoint]:
    return {ep.name: ep for ep in entry_points(group=name)}


def world_model_plugins() -> dict[str, EntryPoint]:
    """Installed ``modo_sim.world_models`` entry points, by name."""
    return _group(WORLD_MODEL_GROUP)


def env_plugins() -> dict[str, EntryPoint]:
    """Installed ``modo_sim.envs`` entry points, by Gymnasium id."""
    return _group(ENV_GROUP)


def resolve_world_model(spec: str) -> EntryPoint | None:
    """The entry point that ``spec`` names (``plugin:NAME``, or a bare ``NAME`` that is an installed plugin)."""
    plugins = world_model_plugins()
    if spec.startswith(PREFIX):
        name = spec[len(PREFIX):]
        if name not in plugins:
            known = ", ".join(sorted(plugins)) or "none installed"
            raise ValueError(f"no world-model plugin named {name!r} (installed: {known})")
        return plugins[name]
    return plugins.get(spec)


def make_world_model(ep: EntryPoint) -> Any:
    """Load a world-model entry point and build the model (a class or a zero-argument factory)."""
    obj = ep.load()
    return obj() if callable(obj) else obj


def register_envs() -> list[str]:
    """Register every ``modo_sim.envs`` entry point with Gymnasium; returns the ids newly registered."""
    from gymnasium.envs.registration import register, registry

    added: list[str] = []
    try:
        plugins = env_plugins()
    except Exception:   # a broken metadata entry must not stop ``import modo_sim``
        return added
    for env_id, ep in plugins.items():
        if env_id in registry:
            continue
        try:
            register(id=env_id, entry_point=ep.value)
        except Exception:
            continue
        added.append(env_id)
    return added


def list_lines() -> list[str]:
    """The "Plugins" section of ``modo-eval list``."""
    lines = ["Plugins (entry points of installed packages):"]
    wms, envs = world_model_plugins(), env_plugins()
    if not wms and not envs:
        return lines + ["  none installed (see docs/plugins.md)"]
    for name, ep in sorted(wms.items()):
        status = ""
        try:
            ep.load()
        except Exception as e:  # report, never fail
            status = f"  [cannot load: {type(e).__name__}: {e}]"
        lines.append(f"  world model  {PREFIX + name:24s} {ep.value}{status}")
    for name, ep in sorted(envs.items()):
        lines.append(f"  environment  {name:24s} {ep.value}")
    return lines

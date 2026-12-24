# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Learned world models for Modo. The working model is ``modo_sim.neural.world_model.ModoWorldModel``.

The placeholder interfaces that used to live here moved to ``modo_sim.experimental``.
"""

from __future__ import annotations

import warnings as _warnings

_MOVED = ("BaseWorldModel", "ConsistencyWorldModel", "WorldModelConfig")


def __getattr__(name: str):
    if name in _MOVED:
        _warnings.warn(f"modo_sim.neural.{name} moved to modo_sim.experimental (a placeholder interface); the old "
                       "import will be removed in a later release", DeprecationWarning, stacklevel=2)
        from modo_sim import experimental

        return getattr(experimental, name)
    raise AttributeError(f"module 'modo_sim.neural' has no attribute {name!r}")


__all__: list[str] = []

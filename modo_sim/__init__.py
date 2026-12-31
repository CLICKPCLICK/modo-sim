# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Modo (modo-sim): Hybrid neuro-physical robotics simulation platform."""

import ctypes.util as _ctypes_util
import os as _os
import sys as _sys

# Headless Linux (no display, e.g. a server, Colab or Kaggle) cannot open a GLFW window for rendering.
# Default to EGL there unless the user chose a backend; must happen before MuJoCo is imported.
# Only when an EGL library exists: without one (a bare container or a fresh conda environment) PyOpenGL cannot bind
# EGL and ``import mujoco`` fails, so the default is left alone and state observations still work.
if (_sys.platform.startswith("linux") and not _os.environ.get("DISPLAY") and not _os.environ.get("WAYLAND_DISPLAY")
        and ("MUJOCO_GL" in _os.environ or _ctypes_util.find_library("EGL"))):
    _os.environ.setdefault("MUJOCO_GL", "egl")
    if _os.environ["MUJOCO_GL"] == "egl":
        _os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

from modo_sim.env import ModoEnv, ModoPushTEnv
from modo_sim.physics import MujocoBackend
from modo_sim.render import BaseRenderer, GaussianSplatRenderer, MuJoCoRenderer
from modo_sim.vector import make_vec

__version__ = "0.10.0"

__all__ = [
    "__version__",
    "BaseRenderer",
    "GaussianSplatRenderer",
    "ModoEnv",
    "ModoPushTEnv",
    "MuJoCoRenderer",
    "MujocoBackend",
    "make_vec",
]


def __getattr__(name: str):
    if name in ("BaseWorldModel", "ConsistencyWorldModel", "WorldModelConfig"):
        import warnings

        warnings.warn(f"modo_sim.{name} moved to modo_sim.experimental (a placeholder interface); the old import "
                      "will be removed in a later release", DeprecationWarning, stacklevel=2)
        from modo_sim import experimental

        return getattr(experimental, name)
    raise AttributeError(f"module 'modo_sim' has no attribute {name!r}")

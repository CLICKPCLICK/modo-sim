# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Modo (modo-sim): Hybrid neuro-physical robotics simulation platform."""

import os as _os
import sys as _sys

# Headless Linux (no display, e.g. a server, Colab or Kaggle) cannot open a GLFW window for rendering.
# Default to EGL there unless the user chose a backend; must happen before MuJoCo is imported.
if _sys.platform.startswith("linux") and not _os.environ.get("DISPLAY") and not _os.environ.get("WAYLAND_DISPLAY"):
    _os.environ.setdefault("MUJOCO_GL", "egl")
    if _os.environ["MUJOCO_GL"] == "egl":
        _os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

from modo_sim.env import ModoEnv, ModoPushTEnv
from modo_sim.neural import BaseWorldModel, ConsistencyWorldModel, WorldModelConfig
from modo_sim.physics import MujocoBackend
from modo_sim.render import BaseRenderer, GaussianSplatRenderer, MuJoCoRenderer
from modo_sim.vector import make_vec

__version__ = "0.8.1"

__all__ = [
    "__version__",
    "BaseRenderer",
    "BaseWorldModel",
    "ConsistencyWorldModel",
    "GaussianSplatRenderer",
    "ModoEnv",
    "ModoPushTEnv",
    "MuJoCoRenderer",
    "MujocoBackend",
    "WorldModelConfig",
    "make_vec",
]

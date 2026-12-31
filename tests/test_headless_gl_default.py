# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""On headless Linux, ``import modo_sim`` picks EGL only when an EGL library exists (conda package build, #488)."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the EGL default is Linux only")

PROBE = (
    "import ctypes.util, os; ctypes.util.find_library = lambda name: {lib!r}; "
    "import modo_sim; print(os.environ.get('MUJOCO_GL', ''))"
)


def _gl_after_import(lib: str | None, **extra: str) -> str:
    env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY", "MUJOCO_GL", "PYOPENGL_PLATFORM")}
    env.update(extra, PYTHONPATH=str(ROOT))
    out = subprocess.run([sys.executable, "-c", PROBE.format(lib=lib)], env=env, capture_output=True, text=True, check=True)
    return out.stdout.strip().splitlines()[-1] if out.stdout.strip() else ""


def test_egl_default_when_the_library_exists():
    assert _gl_after_import("libEGL.so.1") == "egl"


def test_no_egl_default_without_the_library():
    assert _gl_after_import(None) == ""


def test_a_chosen_backend_is_kept():
    assert _gl_after_import(None, MUJOCO_GL="osmesa") == "osmesa"

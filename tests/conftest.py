# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Shared test settings.

Some tests need an offscreen OpenGL renderer (EGL on Linux CI, a desktop context on Windows and macOS).
On a machine without one, those tests would fail for a reason that has nothing to do with Modo. Here they
are reported as skipped instead, with the reason, but only when rendering really cannot start: the check
below tries to open a MuJoCo renderer once per session. Every other failure is reported as usual.

Set ``MODO_REQUIRE_RENDER=1`` to turn this off and make missing rendering a failure.
"""

from __future__ import annotations

import functools
import os
import sys

import pytest

# Same default as modo_sim/__init__.py, but set before any test module imports MuJoCo directly: on headless
# Linux, a test file that imports mujoco before modo_sim would otherwise get GLFW, which aborts the process.
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")
    if os.environ["MUJOCO_GL"] == "egl":
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

_RENDER_ERRORS = (
    "Failed to initialize MuJoCo offscreen renderer",
    "OpenGL",
    "OSMesa",
    "EGL",
    "GLFW",
    "gladLoadGL",
    "CGL",  # macOS: mujoco.cgl.cgl.CGLError: invalid pixel format
)


def rendering_backend() -> str:
    """The OpenGL backend MuJoCo will try: ``MUJOCO_GL`` if set, else the platform's desktop context."""
    if os.environ.get("MUJOCO_GL"):
        return os.environ["MUJOCO_GL"]
    return {"darwin": "cgl"}.get(sys.platform, "glfw")


@functools.lru_cache(maxsize=1)
def rendering_available() -> tuple[bool, str]:
    """Return (True, "") if a MuJoCo offscreen renderer can be created here, else (False, reason)."""
    try:
        import modo_sim  # noqa: F401  (sets MUJOCO_GL on headless Linux)
        import mujoco

        model = mujoco.MjModel.from_xml_string("<mujoco><worldbody><geom size='.1'/></worldbody></mujoco>")
        renderer = mujoco.Renderer(model, 8, 8)
        renderer.close()
        return True, ""
    except Exception as err:  # noqa: BLE001  (any failure means no renderer)
        return False, f"{type(err).__name__}: {str(err).splitlines()[0][:160]}"


def pytest_report_header(config) -> str:
    """One line at the top of every run: which renderer was tried and whether rendering tests will run (issue #452)."""
    ok, reason = rendering_available()
    state = "available" if ok else f"not available ({reason}); rendering tests are reported as skipped"
    return f"modo-sim rendering: {sys.platform}, MUJOCO_GL backend {rendering_backend()}: {state}"


def _is_render_error(excinfo: pytest.ExceptionInfo) -> bool:
    text = f"{excinfo.typename}: {excinfo.value}"
    return any(key in text for key in _RENDER_ERRORS) or excinfo.typename in ("NullFunctionError", "GLError")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if call.excinfo is None or report.outcome != "failed" or os.environ.get("MODO_REQUIRE_RENDER") == "1":
        return
    ok, reason = rendering_available()
    if not ok and _is_render_error(call.excinfo):
        report.outcome = "skipped"
        report.longrepr = (str(item.fspath), item.location[1] or 0, f"Skipped: no offscreen OpenGL renderer ({reason})")


_SLOW_LIST = os.path.join(os.path.dirname(__file__), "slow_tests.txt")


@functools.lru_cache(maxsize=1)
def _slow_ids() -> frozenset[str]:
    """Test ids measured as slow in CI (tests/slow_tests.txt, written by scripts/slow_tests.py; issue #454)."""
    try:
        with open(_SLOW_LIST, encoding="utf-8") as fh:
            return frozenset(line.strip() for line in fh if line.strip() and not line.startswith("#"))
    except OSError:
        return frozenset()


def pytest_collection_modifyitems(config, items):
    """Mark the measured slow tests ``slow``: ``pytest -m "not slow"`` is the quick local run."""
    slow = _slow_ids()
    for item in items:
        if item.nodeid.replace("\\", "/") in slow:
            item.add_marker(pytest.mark.slow)
        report.longrepr = (str(item.fspath), item.location[1] or 0, f"Skipped: no offscreen OpenGL renderer, backend {rendering_backend()} ({reason})")

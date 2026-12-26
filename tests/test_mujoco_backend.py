# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""MuJoCo backend contracts that do not require a working graphics context."""

from __future__ import annotations

import pytest

from modo_sim.physics import mujoco_backend


def test_renderer_initialization_error_has_platform_guidance(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing offscreen context should explain platform fixes and the state-only option."""

    def fail_renderer(*args, **kwargs):
        raise RuntimeError("no GL context")

    monkeypatch.setattr(mujoco_backend.mujoco, "Renderer", fail_renderer)
    backend = mujoco_backend.MujocoBackend()
    with pytest.raises(RuntimeError, match="Failed to initialize MuJoCo offscreen renderer") as excinfo:
        backend.render_rgb()

    message = str(excinfo.value)
    assert "libegl1" in message
    assert "macOS and Windows" in message
    assert "obs_mode='state'" in message
    assert isinstance(excinfo.value.__cause__, RuntimeError)

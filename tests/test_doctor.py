# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""``modo-eval doctor`` (issue #478): every check passes on a good install and fails with a fix on a broken one."""

from __future__ import annotations

import json
import subprocess
import sys
import types

import pytest

from modo_sim import doctor
from modo_sim.cli import main as cli_main
from modo_sim.doctor import FAIL, OK, WARN, Check


def _row(rows, name):
    return next(r for r in rows if r.name == name)


@pytest.fixture
def no_render_process(monkeypatch):
    """Rendering runs in a subprocess; replace it with a fake that reports a good frame."""
    def fake(code, timeout):
        return subprocess.CompletedProcess([], 0, stdout="egl|(128, 128, 3)|255\n", stderr="")
    monkeypatch.setattr(doctor, "_run_python", fake)


def test_python_version(monkeypatch):
    assert doctor.check_python().status == OK
    monkeypatch.setattr(sys, "version_info", (3, 9, 18, "final", 0))
    row = doctor.check_python()
    assert row.status == FAIL and "3.10" in row.fix


def test_mujoco_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "mujoco", None)   # makes ``import mujoco`` raise ImportError
    row = doctor.check_mujoco()
    assert row.status == FAIL and "pip install" in row.fix


def test_mujoco_not_pinned_is_a_warning(monkeypatch):
    monkeypatch.setitem(sys.modules, "mujoco", types.SimpleNamespace(__version__="3.1.0"))
    row = doctor.check_mujoco()
    assert row.status == WARN and "non-canonical" in row.detail and "modo-sim[bench]" in row.fix


def test_physics_step_failure(monkeypatch):
    import gymnasium as gym

    def broken(*a, **k):
        raise RuntimeError("XML parse error")
    monkeypatch.setattr(gym, "make", broken)
    row = doctor.check_physics_step()
    assert row.status == FAIL and "XML parse error" in row.detail and row.fix


def test_physics_step_ok():
    assert doctor.check_physics_step().status == OK


@pytest.mark.parametrize("platform_name", ["linux", "win32", "darwin"])
def test_render_failure_gives_a_platform_fix(monkeypatch, platform_name):
    def fake(code, timeout):
        return subprocess.CompletedProcess([], 1, stdout="", stderr="Traceback ...\nRuntimeError: EGL init failed\n")
    monkeypatch.setattr(doctor, "_run_python", fake)
    monkeypatch.setattr(sys, "platform", platform_name)
    row = doctor.check_render()
    assert row.status == WARN and "EGL init failed" in row.detail
    assert {"linux": "libegl1", "win32": "glfw", "darwin": "glfw"}[platform_name] in row.fix
    assert 'obs_mode="state"' in row.fix


def test_render_timeout_and_black_frame(monkeypatch):
    def timeout(code, t):
        raise subprocess.TimeoutExpired("python", t)
    monkeypatch.setattr(doctor, "_run_python", timeout)
    assert doctor.check_render().status == WARN

    def black(code, t):
        return subprocess.CompletedProcess([], 0, stdout="osmesa|(128, 128, 3)|0\n", stderr="")
    monkeypatch.setattr(doctor, "_run_python", black)
    row = doctor.check_render()
    assert row.status == WARN and "black" in row.detail


def test_render_ok(no_render_process):
    row = doctor.check_render()
    assert row.status == OK and "egl" in row.detail


def test_missing_extra_is_a_warning_with_the_extra_to_install(monkeypatch):
    real = doctor._find_spec
    monkeypatch.setattr(doctor, "_find_spec", lambda name: None if name == "torch" else real(name))
    row = _row(doctor.check_extras(), "extra: torch")
    assert row.status == WARN and row.fix == 'pip install "modo-sim[train]"'


def test_unwritable_cache_fails(monkeypatch, tmp_path):
    blocker = tmp_path / "a_file"
    blocker.write_text("not a folder")
    monkeypatch.setenv("MODO_CACHE", str(blocker / "cache"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf"))
    monkeypatch.chdir(tmp_path)
    rows = doctor.check_caches()
    row = _row(rows, "cache: modo-sim")
    assert row.status == FAIL and "is a file" in row.detail and "MODO_CACHE" in row.fix
    assert _row(rows, "cache: ground truth").status == OK


def test_writable_does_not_create_folders(tmp_path):
    target = tmp_path / "x" / "y"
    ok, detail = doctor._writable(target)
    assert ok and "will be created" in detail and not (tmp_path / "x").exists()


def test_kit_repo_matches_the_cli():
    from modo_sim import cli

    assert doctor.KIT_REPO == cli.KIT_REPO


def test_offline_without_kit_fails(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(doctor, "_kit_cached", lambda: False)
    row = doctor.check_offline()
    assert row.status == FAIL and "while online" in row.fix


@pytest.mark.parametrize("offline,cached", [("", False), ("", None), ("1", True), ("1", None)])
def test_offline_ok_cases(monkeypatch, offline, cached):
    monkeypatch.setenv("HF_HUB_OFFLINE", offline)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    monkeypatch.setattr(doctor, "_kit_cached", lambda: cached)
    assert doctor.check_offline().status == OK


def test_a_check_that_raises_becomes_a_failed_row(monkeypatch):
    def boom():
        raise KeyError("oops")
    monkeypatch.setattr(doctor, "check_offline", boom)
    rows = doctor.run_checks(render=False)
    row = _row(rows, "internet-free mode")
    assert row.status == FAIL and "KeyError" in row.detail
    assert not any(r.name == "rendering" for r in rows)


def test_table_shows_fixes_only_for_problems():
    text = doctor.format_table([Check("a", OK, "fine", "unused"), Check("b", FAIL, "broken", "do this")])
    assert "fix: do this" in text and "unused" not in text and "1 ok, 0 warnings, 1 failures" in text


def test_cli_exit_codes_and_json(monkeypatch, capsys, no_render_process):
    monkeypatch.setattr(doctor, "check_offline", lambda: Check("internet-free mode", OK, "off"))
    monkeypatch.setattr(doctor, "check_caches", lambda: [Check("cache: modo-sim", OK, "/tmp")])
    assert cli_main(["doctor", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert {"python", "mujoco", "physics step", "rendering"} <= {r["name"] for r in rows}
    assert all(set(r) == {"name", "status", "detail", "fix"} for r in rows)

    monkeypatch.setattr(doctor, "check_caches", lambda: [Check("cache: modo-sim", FAIL, "read-only", "fix it")])
    assert cli_main(["doctor", "--no-render"]) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out and "fix: fix it" in out and "rendering" not in out


def test_render_check_names_the_backend_when_mujoco_gl_is_unset(monkeypatch):
    """Issue #180: with MUJOCO_GL unset the check printed "backend (128," instead of "backend default"."""
    import subprocess

    from modo_sim import doctor

    def fake(code, timeout):
        return subprocess.CompletedProcess([], 0, stdout="|(128, 128, 3)|255\n", stderr="")

    monkeypatch.setattr(doctor, "_run_python", fake)
    c = doctor.check_render()
    assert c.status == doctor.OK and c.detail == "backend default: 128x128 rgb_state frame rendered"

    monkeypatch.setattr(doctor, "_run_python", lambda code, timeout: subprocess.CompletedProcess(
        [], 0, stdout="egl|(128, 128, 3)|0\n", stderr=""))
    c = doctor.check_render()
    assert c.status == doctor.WARN and "backend egl" in c.detail and "all black" in c.detail

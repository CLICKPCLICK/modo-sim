# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Entry-point plugins (issue #481): an installed outside package adds a world model and a task."""

from __future__ import annotations

import importlib
from pathlib import Path
import shutil
import sys

import pytest

from modo_sim import plugins

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "example_plugin"


@pytest.fixture
def installed(tmp_path, monkeypatch):
    """Install the example plugin the way pip lays it out: the package plus a .dist-info with entry_points.txt."""
    site = tmp_path / "site"
    shutil.copytree(FIXTURE / "modo_example_plugin", site / "modo_example_plugin")
    info = site / "modo_example_plugin-0.1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: modo-example-plugin\nVersion: 0.1.0\n")
    text = (FIXTURE / "pyproject.toml").read_text(encoding="utf-8")
    groups = [g.split("]", 1) for g in text.split('[project.entry-points."')[1:]]
    ini = "".join(f"[{name.rstrip(chr(34))}]\n" + body.strip().replace('"', "") + "\n\n" for name, body in groups)
    (info / "entry_points.txt").write_text(ini)
    monkeypatch.syspath_prepend(str(site))
    importlib.invalidate_caches()
    yield
    sys.modules.pop("modo_example_plugin", None)


def test_nothing_installed_by_default():
    assert "example-still" not in plugins.world_model_plugins()
    assert "none installed" in "\n".join(plugins.list_lines()) or plugins.world_model_plugins() \
        or plugins.env_plugins()


def test_plugin_is_found_and_listed(installed):
    assert "example-still" in plugins.world_model_plugins()
    assert "ExamplePluginPushT-v0" in plugins.env_plugins()
    from modo_sim.cli import list_text

    text = list_text()
    assert "plugin:example-still" in text and "ExamplePluginPushT-v0" in text


def test_world_model_loads_by_plugin_name(installed):
    from modo_sim.bench.world_model_api import load_world_model

    for spec in ("plugin:example-still", "example-still"):
        wm = load_world_model(spec)
        assert wm.name == "example-still" and wm.privileged is False
    with pytest.raises(ValueError, match="no world-model plugin"):
        load_world_model("plugin:missing")


def test_env_plugin_registers_with_gymnasium(installed):
    import gymnasium as gym
    from gymnasium.envs.registration import registry

    registry.pop("ExamplePluginPushT-v0", None)
    assert "ExamplePluginPushT-v0" in plugins.register_envs()
    env = gym.make("ExamplePluginPushT-v0", obs_mode="state")
    obs, _ = env.reset(seed=0)
    env.step(env.action_space.sample())
    env.close()
    assert "ExamplePluginPushT-v0" not in plugins.register_envs()   # registered once
    registry.pop("ExamplePluginPushT-v0", None)


def test_plugin_cannot_replace_a_builtin_task(installed, monkeypatch):
    from importlib.metadata import EntryPoint

    fake = {"ModoPushT-v0": EntryPoint("ModoPushT-v0", "modo_example_plugin:ExamplePushT", plugins.ENV_GROUP)}
    monkeypatch.setattr(plugins, "env_plugins", lambda: fake)
    import gymnasium as gym

    before = gym.spec("ModoPushT-v0").entry_point
    assert plugins.register_envs() == []
    assert gym.spec("ModoPushT-v0").entry_point == before

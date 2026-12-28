# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""docs/env-spaces.md matches the registered environments (issue #455)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

import modo_sim  # noqa: F401 - registers the environments

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("make_env_spaces", ROOT / "scripts" / "make_env_spaces.py")
assert _spec is not None and _spec.loader is not None
mes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mes)

MODO_IDS = mes.registered_ids()


def test_runtime_variants_are_left_out():
    from modo_sim.bench.shift import register_shift

    variant = register_shift("heavy")   # registered at run time, like the --shift option does
    assert variant in gym.registry and variant not in mes.registered_ids()
    assert "ModoPushT-v0" in mes.registered_ids()


def test_page_is_up_to_date():
    """Fails when an environment changes without `python scripts/make_env_spaces.py` being rerun."""
    assert mes.PAGE.read_text(encoding="utf-8") == mes.render_page(), \
        "docs/env-spaces.md is out of date: run python scripts/make_env_spaces.py"


def test_every_environment_has_a_section_and_a_layout_of_its_size():
    page = mes.PAGE.read_text(encoding="utf-8")
    for env_id in MODO_IDS:
        assert f"## {env_id}\n" in page
        d = mes.describe(env_id)
        assert len(d["state_rows"]) == d["state_shape"][0]


def test_a_layout_of_the_wrong_size_is_refused(monkeypatch):
    monkeypatch.setitem(mes.STATE_LAYOUTS, "push", mes.STATE_LAYOUTS["push"][:-1])
    with pytest.raises(SystemExit, match="update STATE_LAYOUTS"):
        mes.describe("ModoPushT-v0")


def test_check_mode(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(mes, "PAGE", tmp_path / "env-spaces.md")
    assert mes.main(["--check"]) == 1
    assert mes.main([]) == 0 and mes.main(["--check"]) == 0


def test_documented_state_values_match_a_rollout():
    """A spot check of the units: the Push-T yaw entries are a unit vector, the pick-and-place quaternion too."""
    env = gym.make("ModoPushT-v0", obs_mode="state")
    obs, _ = env.reset(seed=0)
    s = obs["state"]
    assert np.isclose(s[6] ** 2 + s[7] ** 2, 1.0, atol=1e-5)
    env.close()
    env = gym.make("ModoPickPlace-v1", obs_mode="state")
    obs, _ = env.reset(seed=0)
    assert np.isclose(np.linalg.norm(obs["state"][7:11]), 1.0, atol=1e-5)
    env.close()


@pytest.mark.parametrize("env_id", MODO_IDS)
def test_rgb_state_frame_is_as_documented(env_id):
    env = gym.make(env_id, obs_mode="rgb_state")
    try:
        obs, _ = env.reset(seed=0)
        assert obs["rgb"].shape == (128, 128, 3) and obs["rgb"].dtype == np.uint8
    finally:
        env.close()

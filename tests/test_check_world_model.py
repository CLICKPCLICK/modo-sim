# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from check_world_model import check  # noqa: E402


class WrongShape:
    """reset() forgets the context dimension."""
    name, context, privileged = "wrong_shape", 2, False

    def reset(self, frames, actions, states=None):
        return np.zeros(6, np.float32)

    def step(self, action):
        return np.zeros(6, np.float32)


class Centimetres:
    """Right shapes, but positions in cm instead of metres and a fixed pose."""
    name, context, privileged = "centimetres", 2, False

    def reset(self, frames, actions, states=None):
        return np.tile(np.array([10.0, 10.0, 10.0, 10.0, 1.0, 0.0], np.float32), (2, 1))

    def step(self, action):
        return np.array([10.0, 10.0, 10.0, 10.0, 1.0, 0.0], np.float32)


def test_oracle_passes():
    rep = check("oracle", episodes=1, steps=5)
    assert rep["ok"], rep
    assert rep["readout_t_pos_err_cm"] < 0.01


def test_wrong_shape_fails():
    rep = check(f"{__name__}:WrongShape", episodes=1, steps=5)
    assert not rep["ok"]
    assert any("expected (2, 6)" in e for e in rep["errors"])


def test_units_mistake_is_flagged():
    rep = check(f"{__name__}:Centimetres", episodes=1, steps=5)
    assert rep["ok"]  # shapes are right, so this is a warning, not an error
    assert any("check units" in w for w in rep["warnings"])

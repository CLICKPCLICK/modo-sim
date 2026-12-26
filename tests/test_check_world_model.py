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


# --- batch parity, determinism and action response (issue #126) ---------------------------------------------

class Kinematic:
    """A good stand-in: the pusher follows the actions, the block stays where the context left it."""
    name, context, privileged = "kinematic", 2, False

    def reset(self, frames, actions, states=None):
        self.p = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        return np.tile(self.p, (2, 1)).astype(np.float32)

    def step(self, action):
        self.p = self.p.copy()
        self.p[:2] += 0.02 * np.asarray(action, np.float64)
        return self.p.astype(np.float32)


class KinematicBatch(Kinematic):
    """Correct native batch interface."""
    name, batched = "kinematic_batch", True

    def reset_batch(self, frames, actions, states=None):
        self.P = np.tile(np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0]), (len(frames), 1))
        return np.repeat(self.P[:, None], 2, 1).astype(np.float32)

    def step_batch(self, actions):
        self.P = self.P.copy()
        self.P[:, :2] += 0.02 * np.asarray(actions, np.float64)
        return self.P.astype(np.float32)


class SharedSlots(KinematicBatch):
    """Bad batch interface: every slot moves with the sum of all slots' actions."""
    name = "shared_slots"

    def step_batch(self, actions):
        self.P = self.P.copy()
        self.P[:, :2] += 0.02 * np.asarray(actions, np.float64).sum(0)
        return self.P.astype(np.float32)


class Noisy(Kinematic):
    """Adds fresh random noise every step, so two identical runs differ."""
    name = "noisy"

    def step(self, action):
        return (super().step(action) + np.random.default_rng().normal(0, 1e-3, 6)).astype(np.float32)


class Frozen(Kinematic):
    """Ignores the actions."""
    name = "frozen_stand_in"

    def step(self, action):
        return self.p.astype(np.float32)


def _check(cls):
    return check(f"{__name__}:{cls}", episodes=2, steps=5)


def test_good_models_pass_every_new_check():
    for cls, parity in (("Kinematic", None), ("KinematicBatch", True)):
        rep = _check(cls)
        assert rep["ok"], rep
        assert {k: v["ok"] for k, v in rep["checks"].items()} == {
            "batch_parity": parity, "determinism": True, "action_response": True}
    assert "no reset_batch" in _check("Kinematic")["checks"]["batch_parity"]["reason"]


def test_shared_batch_slots_fail_batch_parity():
    rep = _check("SharedSlots")
    assert not rep["ok"]
    assert rep["checks"]["batch_parity"]["ok"] is False
    assert any(e.startswith("batch_parity:") for e in rep["errors"])
    assert rep["checks"]["determinism"]["ok"] and rep["checks"]["action_response"]["ok"]


def test_random_sampling_fails_determinism():
    rep = _check("Noisy")
    assert rep["ok"]                      # a warning: sampling may be on purpose
    assert rep["checks"]["determinism"]["ok"] is False
    assert any(w.startswith("determinism:") for w in rep["warnings"])


def test_frozen_model_fails_action_response():
    rep = _check("Frozen")
    assert rep["ok"]                      # a warning: the frozen baseline is legitimate
    assert rep["checks"]["action_response"]["ok"] is False
    assert "ignores actions" in rep["checks"]["action_response"]["reason"]


def test_skip_extra_keeps_the_old_report():
    rep = check(f"{__name__}:Kinematic", episodes=1, steps=3, extra=False)
    assert "checks" not in rep and rep["ok"]


def test_cli_prints_pass_fail_lines(monkeypatch, capsys):
    import pytest

    from modo_sim.bench import check as chk

    monkeypatch.setattr(sys, "argv", ["check", "--world-model", f"{__name__}:Frozen", "--episodes", "2", "--steps", "3"])
    with pytest.raises(SystemExit) as e:
        chk.main()
    out = capsys.readouterr().out
    assert e.value.code == 0
    assert "batch parity: SKIP" in out and "action response: FAIL" in out and "determinism : PASS" in out

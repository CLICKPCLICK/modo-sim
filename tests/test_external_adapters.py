# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Dry run of the DINO-WM / JEPA-WM adapter (benchmarks/external/jepa_wms_modo.py) with a stand-in model."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.external import jepa_wms_modo as jm  # noqa: E402
from modo_sim.bench.world_model_api import load_world_model  # noqa: E402


class StandInBackend:
    """A 'world model' whose latent is the pose itself: the block moves with the commanded pusher displacement."""

    def __init__(self):
        self.calls = []

    def encode(self, frames224, proprio_px):
        assert frames224.shape[1:] == (224, 224, 3) and frames224.dtype == np.uint8
        assert proprio_px.shape == (len(frames224), 4)
        self.calls.append(("encode", proprio_px.copy()))
        return np.tile(np.array([[0.0, 0.0, 0.1, -0.05, 1.0, 0.0]]), (len(frames224), 1))

    def predict(self, state, pymunk_actions):
        assert pymunk_actions.shape == (jm.FS, 2)
        self.calls.append(("predict", pymunk_actions.copy()))
        move_px = pymunk_actions.sum(0) * jm.PYMUNK_ACTION_PX
        s = state.copy()
        s[:, 2:4] += np.array([move_px[0], -move_px[1]]) / jm.PX_PER_M
        return s

    def readout(self, state):
        return state


class StandInWM(jm.LatentWMAdapter):
    name = "stand-in"

    def make_backend(self):
        return StandInBackend()


def test_coordinates_match_modo_and_pymunk():
    assert np.allclose(jm.modo_to_px([-jm.HALF, jm.HALF]), [0, 0])        # Modo top-left -> pixel (0, 0)
    assert np.allclose(jm.modo_to_px([jm.HALF, -jm.HALF]), [512, 512])
    assert np.allclose(jm.modo_to_px([0.0, 0.0]), [256, 256])
    p = jm.proprio(np.array([[0.0, 0.1]]))
    assert p.shape == (1, 4) and p[0, 1] < 256 and np.all(p[0, 2:] == 0)


def test_chunk_keeps_the_displacement():
    deltas = np.tile([[1.0, -0.5]], (jm.CHUNK, 1))
    acts = jm.chunk_to_pymunk(deltas)
    assert acts.shape == (jm.FS, 2)
    move_px = acts.sum(0) * jm.PYMUNK_ACTION_PX
    move_m = deltas.sum(0) * jm.MODO_ACTION_M
    assert np.allclose(move_px, [move_m[0] * jm.PX_PER_M, -move_m[1] * jm.PX_PER_M], atol=1e-3)
    assert jm.CHUNK * 0.02 == pytest.approx(jm.FS * 0.1)   # same physical time per model step


def test_resize_frames():
    f = np.zeros((2, 128, 128, 3), np.uint8)
    f[:, :64] = 200
    big = jm.resize_frames(f)
    assert big.shape == (2, 224, 224, 3) and big.dtype == np.uint8 and big[0, 0, 0, 0] == 200 and big[0, -1, 0, 0] == 0


def test_adapter_interface_and_chunking():
    wm = StandInWM()
    poses = wm.reset(np.zeros((1, 128, 128, 3), np.uint8), np.zeros((0, 2), np.float32))
    assert poses.shape == (1, 6)
    for t in range(jm.CHUNK - 1):
        p = wm.step(np.array([0.5, 0.0]))
        assert p.shape == (6,) and np.allclose(p[2:4], [0.1, -0.05])      # block waits for the chunk
    assert p[0] == pytest.approx((jm.CHUNK - 1) * 0.5 * jm.MODO_ACTION_M)    # pusher is dead-reckoned
    p = wm.step(np.array([0.5, 0.0]))
    assert p[2] == pytest.approx(0.1 + jm.CHUNK * 0.5 * jm.MODO_ACTION_M)    # the model moved the block
    kinds = [c[0] for c in wm.backend.calls]
    assert kinds == ["encode", "encode", "predict"]


def test_load_world_model_and_batch():
    wm = load_world_model("benchmarks.external.jepa_wms_modo:DinoWM")
    assert wm.context == 1 and not wm.privileged and wm._backend is None   # nothing downloaded yet
    b = StandInWM()
    poses = b.reset_batch(np.zeros((3, 1, 128, 128, 3), np.uint8), np.zeros((3, 0, 2), np.float32))
    assert poses.shape == (3, 1, 6) and all(m.backend is b.backend for m in b._episodes)
    assert b.step_batch(np.zeros((3, 2))).shape == (3, 6)


def test_jepa_backend_needs_the_repo(monkeypatch):
    monkeypatch.delenv("MODO_JEPA_WMS_REPO", raising=False)
    with pytest.raises(RuntimeError, match="MODO_JEPA_WMS_REPO"):
        jm.JepaWM().backend


def test_readout_fit_shapes():
    import torch

    z = torch.randn(6, 1, 16, 16, 384)
    ro = jm.fit_readout(z, np.zeros((6, 6), np.float32), epochs=1)
    with torch.no_grad():
        assert ro(z).shape == (6, 6)


def test_benchmark_runs_the_adapter():
    from modo_sim.bench.fidelity import run_benchmark

    r = run_benchmark(f"{__name__}:StandInWM", references=True, seeds=1, horizon=30, bootstrap=0, batch=True)
    assert [p["policy"] for p in r["policies"]] == ["random", "hold"]
    assert all(0.0 <= p["wm_final_coverage"] <= 1.0 for p in r["policies"])

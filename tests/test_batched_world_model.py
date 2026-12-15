# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from world_model_api import ModoWorldModelV0, WorldModelAPI  # noqa: E402


class Counter(WorldModelAPI):
    """A model with per-episode state: the pose drifts by the sum of the actions."""
    name, context = "counter", 2

    def reset(self, frames, actions, states=None):
        self.p = np.zeros(6, np.float32)
        self.p[4] = 1.0
        self.p[2] = float(frames[-1].mean()) / 255.0
        return np.stack([self.p, self.p])

    def step(self, action):
        self.p[:2] += np.asarray(action, np.float32)
        return self.p.copy()


def _inputs(B, K, rng):
    return (rng.integers(0, 255, (B, K, 128, 128, 3), dtype=np.uint8),
            rng.uniform(-1, 1, (B, K - 1, 2)).astype(np.float32),
            rng.uniform(-1, 1, (5, B, 2)).astype(np.float32))


def test_fallback_keeps_episodes_independent():
    rng = np.random.default_rng(0)
    m = Counter()
    frames, acts, future = _inputs(4, 2, rng)
    batched_read = m.reset_batch(frames, acts)
    batched = [m.step_batch(future[t]) for t in range(5)]
    assert batched_read.shape == (4, 2, 6) and batched[-1].shape == (4, 6)
    for b in range(4):
        single = Counter()
        single.reset(frames[b], acts[b])
        out = [single.step(future[t, b]) for t in range(5)]
        np.testing.assert_allclose(np.array(out), np.array(batched)[:, b])


def test_world_model_v0_batched_matches_single(tmp_path):
    from modo_sim.neural.world_model import ModoWorldModel, WorldModelConfig

    torch.manual_seed(0)
    net = ModoWorldModel(WorldModelConfig())
    for p in net.dynamics.out.parameters():   # zero-initialised by design; give the test some dynamics
        torch.nn.init.normal_(p, std=0.05)
    net.save(tmp_path / "wm.pt")
    wm = ModoWorldModelV0(tmp_path / "wm.pt")
    assert wm.batched
    rng = np.random.default_rng(1)
    frames, acts, future = _inputs(3, wm.context, rng)
    read = wm.reset_batch(frames, acts)
    batched = np.array([wm.step_batch(future[t]) for t in range(5)])
    for b in range(3):
        r1 = wm.reset(frames[b], acts[b])
        np.testing.assert_allclose(r1, read[b], atol=1e-4)
        single = np.array([wm.step(future[t, b]) for t in range(5)])
        np.testing.assert_allclose(single, batched[:, b], atol=1e-4)

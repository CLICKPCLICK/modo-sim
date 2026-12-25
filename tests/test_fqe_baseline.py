# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Pieces of the FQE ranking baseline (benchmarks/fqe_baseline.py) on small known cases."""

import importlib.util
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fqe_baseline", ROOT / "benchmarks" / "fqe_baseline.py")
fqe_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fqe_mod)


def test_histories_pad_at_the_episode_start() -> None:
    S = np.arange(4, dtype=np.float32)[:, None].repeat(11, 1)
    ep = {"states": S, "deltas": np.zeros((3, 2), np.float32)}
    cur = fqe_mod.histories([ep], 2, next_state=False)[:, :, 0]
    nxt = fqe_mod.histories([ep], 2, next_state=True)[:, :, 0]
    assert cur.tolist() == [[0, 0], [0, 1], [1, 2]]
    assert nxt.tolist() == [[0, 1], [1, 2], [2, 3]]


def test_noise_deltas_are_valid_actions() -> None:
    from modo_sim.physics.mujoco_backend import MujocoBackend

    rng, b = np.random.default_rng(0), MujocoBackend()
    s = np.zeros((5, 11), np.float32)
    for kind in ("expert_noise", "random"):
        d = fqe_mod.noise_deltas(s, kind, 4, rng, b)
        assert d.shape == (5, 4, 2) and np.all(np.abs(d) <= 1)


def test_policy_value_mixes_planned_and_noise_actions() -> None:
    torch.manual_seed(0)
    q = fqe_mod.QNet(np.zeros(11, np.float32), np.ones(11, np.float32))
    s, det, noise = torch.randn(6, 11), torch.rand(6, 2), torch.rand(6, 3, 2)
    with torch.no_grad():
        q_det = q(s, det)
        q_noise = q(s[:, None].expand(6, 3, 11).reshape(18, 11), noise.reshape(18, 2)).reshape(6, 3).mean(1)
        v = fqe_mod.policy_value(q, s, {"det": det, "noise": noise, "eps": 0.25})
    assert torch.allclose(v, 0.75 * q_det + 0.25 * q_noise, atol=1e-6)


def test_fqe_recovers_a_constant_reward() -> None:
    n = 256
    s = torch.randn(n, 11)
    data = {"s": s, "a": torch.zeros(n, 2), "s2": torch.randn(n, 11), "r": torch.full((n,), 0.4),
            "mean": np.zeros(11, np.float32), "std": np.ones(11, np.float32)}
    acts = {"det": torch.zeros(n, 2), "noise": None, "eps": 0.0}
    start = (torch.randn(8, 11), {"det": torch.zeros(8, 2), "noise": None, "eps": 0.0})
    v = fqe_mod.fqe(data, acts, start, gamma=0.5, iters=15, steps=60, batch=128, seed=0)
    assert abs(v - 0.4) < 0.03

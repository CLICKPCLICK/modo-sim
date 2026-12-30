# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Chunked dataset loading gives exactly the old output (issue #496)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from modo_sim.neural.ensemble_dynamics import _npz_shape, load_transitions


def _old(data, max_episodes=None):
    """The previous implementation: collect per-episode arrays, then join them."""
    X, Y = [], []
    for p in sorted(Path(data).glob("chunk_*/episode_*.npz"))[:max_episodes]:
        with np.load(p) as z:
            S, A = z["state"].astype(np.float32), z["action"].astype(np.float32)
        X.append(np.concatenate([S[:-1], A], 1))
        Y.append(S[1:] - S[:-1])
    return np.concatenate(X), np.concatenate(Y)


@pytest.fixture
def episodes(tmp_path):
    rng = np.random.default_rng(0)
    for i in range(7):
        p = tmp_path / f"chunk_{i // 3:03d}" / f"episode_{i:06d}.npz"
        p.parent.mkdir(exist_ok=True)
        n = int(rng.integers(5, 40))
        np.savez_compressed(p, state=rng.normal(size=(n + 1, 11)), action=rng.normal(size=(n, 2)).astype(np.float32))
    return tmp_path


@pytest.mark.parametrize("max_episodes", [None, 3, 1])
def test_identical_to_the_old_loader(episodes, max_episodes):
    new, old = load_transitions(episodes, max_episodes), _old(episodes, max_episodes)
    for a, b in zip(new, old):
        assert a.dtype == b.dtype and np.array_equal(a, b)


def test_shape_from_the_header(episodes):
    p = next(episodes.rglob("*.npz"))
    with np.load(p) as z:
        assert _npz_shape(p, "state") == z["state"].shape


def test_no_episodes(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_transitions(tmp_path)

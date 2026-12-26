# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""scripts/export_minari.py (issue #267): Modo episodes -> Minari, round trip on tiny local episodes."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

minari = pytest.importorskip("minari")
try:
    import h5py  # noqa: F401
    FMT = "hdf5"
except ImportError:  # the dev extras have pyarrow; Minari's arrow storage needs nothing else
    pytest.importorskip("pyarrow")
    FMT = "arrow"

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("export_minari", ROOT / "scripts" / "export_minari.py")
em = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(em)


@pytest.fixture()
def episodes(tmp_path, monkeypatch):
    monkeypatch.setenv("MINARI_DATASETS_PATH", str(tmp_path / "minari"))
    d = tmp_path / "data" / "chunk_000"
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    eps = []
    for i, (T, ok) in enumerate(((12, True), (9, False))):
        ep = {"rgb": rng.integers(0, 255, (T + 1, 128, 128, 3), dtype=np.uint8),
              "state": rng.normal(size=(T + 1, 11)).astype(np.float32),
              "action": rng.uniform(-1, 1, (T, 2)).astype(np.float32),
              "reward": rng.uniform(0, 1, T).astype(np.float32),
              "success": np.asarray(ok), "seed": np.asarray(100 + i)}
        np.savez(d / f"episode_{i:06d}.npz", **ep)
        eps.append(ep)
    return tmp_path / "data", eps


def test_round_trip_preserves_states_and_actions(episodes):
    data, eps = episodes
    ds = em.export(data, "modo/test-pusht-v0", data_format=FMT)
    back = minari.load_dataset("modo/test-pusht-v0")
    assert back.total_episodes == 2 and back.total_steps == 12 + 9
    for ep, orig in zip(back.iterate_episodes(), eps):
        np.testing.assert_array_equal(ep.observations["state"], orig["state"])
        np.testing.assert_array_equal(ep.actions, orig["action"])
        np.testing.assert_allclose(ep.rewards, orig["reward"], rtol=1e-6)
    first, second = list(back.iterate_episodes())
    assert first.terminations[-1] and not first.truncations[-1]          # solved: terminated
    assert second.truncations[-1] and not second.terminations[-1]        # time limit: truncated
    assert not first.terminations[:-1].any()
    assert ds.spec.env_spec.id == "ModoPushT-v0"


def test_frames_are_exported_on_request(episodes):
    data, eps = episodes
    em.export(data, "modo/test-pusht-frames-v0", with_frames=True, max_episodes=1, data_format=FMT)
    ep = next(minari.load_dataset("modo/test-pusht-frames-v0").iterate_episodes())
    np.testing.assert_array_equal(ep.observations["rgb"], eps[0]["rgb"])
    np.testing.assert_array_equal(ep.observations["state"], eps[0]["state"])


def test_bad_inputs(tmp_path):
    with pytest.raises(FileNotFoundError):
        em.episodes(tmp_path)
    p = tmp_path / "x.npz"
    np.savez(p, state=np.zeros((5, 11), np.float32), action=np.zeros((5, 2), np.float32))
    with pytest.raises(ValueError, match="expected T\\+1"):
        em.to_buffer(p)

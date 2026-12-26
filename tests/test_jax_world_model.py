# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The JAX / Flax world-model template (examples/jax_world_model.py, issue #272). Skipped without JAX."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("flax")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))

import jax_world_model as jwm  # noqa: E402


def test_passes_the_api_check(monkeypatch):
    from modo_sim.bench.check import check

    monkeypatch.chdir(ROOT / "examples")
    monkeypatch.delenv("MODO_JAX_PARAMS", raising=False)
    rep = check("jax_world_model:JaxWorldModel", episodes=2, steps=8)
    assert rep["ok"], rep["errors"]


def test_single_and_batch_paths_agree_in_the_benchmark():
    from modo_sim.bench.fidelity import run_benchmark

    kw = dict(expert_eps=(0.0,), seeds=2, horizon=8, bootstrap=0)
    a = run_benchmark("jax_world_model:JaxWorldModel", batch=False, **kw)
    b = run_benchmark("jax_world_model:JaxWorldModel", batch=True, **kw)
    for x, y in zip(a["policies"], b["policies"]):
        np.testing.assert_allclose(x["wm_final_coverage_per_seed"], y["wm_final_coverage_per_seed"], atol=1e-6)


def test_training_and_loading_the_parameters(tmp_path, monkeypatch):
    pytest.importorskip("optax")
    d = tmp_path / "data" / "chunk_000"
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in range(2):
        s = rng.normal(size=(21, 11)).astype(np.float32)
        np.savez(d / f"episode_{i:06d}.npz", state=s, action=rng.uniform(-1, 1, (20, 2)).astype(np.float32))
    out = tmp_path / "p.msgpack"
    params, losses = jwm.train(tmp_path / "data", out, steps=30, batch=16, log=lambda *a: None)
    assert out.exists() and np.mean(losses[-5:]) < np.mean(losses[:5])
    monkeypatch.setenv("MODO_JAX_PARAMS", str(out))
    wm = jwm.JaxWorldModel()
    import jax

    same = jax.tree_util.tree_all(jax.tree_util.tree_map(lambda x, y: bool(np.array_equal(x, y)), wm.params, params))
    assert same
    p = wm.reset(np.zeros((2, 128, 128, 3), np.uint8), np.zeros((1, 2), np.float32))
    assert p.shape == (2, 6) and wm.step(np.array([0.5, 0.0])).shape == (6,)

# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""DreamerV3-style adapter (benchmarks/external/dreamerv3_modo.py, issue #257), offline with a tiny model."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.external import dreamerv3_modo as dv  # noqa: E402

TINY = dv.Config(depth=4, deter=16, groups=4, classes=4, hidden=16)


class TinyDreamerV3(dv.DreamerV3WM):
    """A stand-in: the real architecture with tiny sizes and fixed random weights."""

    name = "dreamerv3 tiny stand-in"

    def __init__(self):
        torch.manual_seed(0)
        super().__init__(dv.build(TINY).eval())


def _episodes(n=2, T=12):
    rng = np.random.default_rng(0)
    out = []
    for _ in range(n):
        s = rng.normal(size=(T + 1, 11)).astype(np.float32)
        out.append({"rgb": rng.integers(0, 255, (T + 1, 128, 128, 3), dtype=np.uint8), "state": s,
                    "action": rng.uniform(-1, 1, (T, 2)).astype(np.float32)})
    return out


def _write(tmp_path, eps):
    d = tmp_path / "data" / "chunk_000"
    d.mkdir(parents=True)
    for i, e in enumerate(eps):
        np.savez(d / f"episode_{i:06d}.npz", **e)
    return tmp_path / "data"


def test_shapes_unit_yaw_and_categorical_latents():
    m = dv.build(TINY)
    h, z = m.initial(3, "cpu")
    h, prior = m.img_step(h, z, torch.zeros(3, 2))
    one = m.sample(prior, mode=True)
    assert one.shape == (3, TINY.groups * TINY.classes)
    assert torch.allclose(one.view(3, TINY.groups, TINY.classes).sum(-1), torch.ones(3, TINY.groups))
    p = m.probs(prior)
    assert float(p.min()) >= TINY.unimix / TINY.classes - 1e-7          # 1% unimix keeps every class possible
    wm = TinyDreamerV3()
    poses = wm.reset(np.zeros((2, 128, 128, 3), np.uint8), np.zeros((1, 2), np.float32))
    assert poses.shape == (2, 6) and np.allclose(np.linalg.norm(poses[:, 4:], axis=1), 1, atol=1e-5)
    assert wm.step(np.array([0.3, -0.2])).shape == (6,)


def test_loss_parts_and_free_bits():
    m = dv.build(TINY)
    fr, ac, po = dv.sample_batch(_episodes(), np.random.default_rng(1), batch=2, length=4)
    total, parts = dv.loss_fn(m, fr, ac, po)
    assert np.isfinite(float(total)) and set(parts) == {"recon", "pose", "kl_dyn", "kl_rep"}
    assert parts["kl_dyn"] >= TINY.free_nats - 1e-6 and parts["kl_rep"] >= TINY.free_nats - 1e-6
    total.backward()


def test_symlog_round_trip():
    x = torch.tensor([-3.0, -0.1, 0.0, 0.2, 5.0])
    assert torch.allclose(dv.symexp(dv.symlog(x)), x, atol=1e-6)


def test_passes_the_api_check():
    from modo_sim.bench.check import check

    rep = check(f"{__name__}:TinyDreamerV3", episodes=2, steps=8)
    assert rep["ok"], rep["errors"]


def test_batch_and_single_paths_agree():
    from modo_sim.bench.fidelity import run_benchmark

    kw = dict(expert_eps=(0.0,), seeds=3, horizon=10, bootstrap=0)
    a = run_benchmark(f"{__name__}:TinyDreamerV3", batch=False, **kw)
    b = run_benchmark(f"{__name__}:TinyDreamerV3", batch=True, **kw)
    for pa, pb in zip(a["policies"], b["policies"]):
        assert pa["wm_final_coverage_per_seed"] == pb["wm_final_coverage_per_seed"], pa["policy"]


def test_stopped_and_resumed_training_matches_one_run(tmp_path):
    data = _write(tmp_path, _episodes())
    kw = dict(batch=2, length=4, save_every=2, cfg=TINY, log=lambda *a: None)
    one = dv.train(data, tmp_path / "one", steps=4, **kw)
    dv.train(data, tmp_path / "two", steps=2, **kw)                  # stopped after 2 steps
    two = dv.train(data, tmp_path / "two", steps=4, **kw)            # resumed
    assert two["step"] == 4
    for k, v in one["model"].items():
        assert torch.equal(v, two["model"][k]), k


def test_adapter_loads_a_trained_checkpoint(tmp_path, monkeypatch):
    data = _write(tmp_path, _episodes())
    dv.train(data, tmp_path / "run", steps=2, batch=2, length=4, save_every=1, cfg=TINY, log=lambda *a: None)
    monkeypatch.setenv("MODO_DREAMERV3_CKPT", str(tmp_path / "run" / "last.pt"))
    from modo_sim.bench.world_model_api import load_world_model

    wm = load_world_model("benchmarks.external.dreamerv3_modo:DreamerV3WM")
    assert not wm.privileged
    assert wm.reset(np.zeros((2, 128, 128, 3), np.uint8), np.zeros((1, 2), np.float32)).shape == (2, 6)
    monkeypatch.delenv("MODO_DREAMERV3_CKPT")
    with pytest.raises(RuntimeError, match="MODO_DREAMERV3_CKPT"):
        dv.DreamerV3WM().model

# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""DIAMOND-style diffusion world model (benchmarks/external/diamond_modo.py, issue #258), tiny CPU stand-in."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.external import diamond_modo as dm  # noqa: E402

TINY = dm.DiamondConfig(img=16, context=3, width=8, mults=(1, 2), blocks=1, cond=16, steps=2)


class TinyDiamond(dm.DiamondPredictor):
    """The real architecture with tiny sizes and fixed random weights (its frames are noise)."""

    def __init__(self):
        torch.manual_seed(0)
        super().__init__(dm.build(TINY))


class CopyLastNet(torch.nn.Module):
    """A stand-in raw network F whose EDM denoiser D(x; sigma) returns the newest past frame exactly.

    It goes through the real preconditioning, sampler, context update and pose reader, and its frames are
    readable scenes, so the API check can run on it.
    """

    cfg = dm.DiamondConfig(img=128, context=3, steps=3)

    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x_in, c_noise, past, actions):
        sigma = (4 * c_noise).exp()
        c_skip, c_out, c_in, _ = (c[:, None, None, None] for c in dm.precond(sigma))
        return (past[:, -1] - c_skip * (x_in / c_in)) / c_out


class CopyLastDiamond(dm.DiamondPredictor):
    def __init__(self):
        super().__init__(CopyLastNet())


def _episodes(n=2, T=10):
    rng = np.random.default_rng(0)
    return [{"rgb": rng.integers(0, 255, (T + 1, 128, 128, 3), dtype=np.uint8),
             "state": rng.normal(size=(T + 1, 11)).astype(np.float32),
             "action": rng.uniform(-1, 1, (T, 2)).astype(np.float32)} for _ in range(n)]


def _write(tmp_path, eps):
    d = tmp_path / "data" / "chunk_000"
    d.mkdir(parents=True)
    for i, e in enumerate(eps):
        np.savez(d / f"episode_{i:06d}.npz", **e)
    return tmp_path / "data"


def test_edm_preconditioning_and_schedule():
    sigma = torch.tensor([1e-3, 0.5, 5.0])
    c_skip, c_out, c_in, _ = dm.precond(sigma)
    assert torch.allclose(c_skip[1], torch.tensor(0.5)) and torch.allclose(c_out[1], torch.tensor(0.5 ** 0.5 / 2))
    assert c_skip[0] > 0.99 and c_skip[2] < 0.01                     # small noise: keep x; large: predict
    assert torch.allclose(c_in, 1 / (sigma ** 2 + 0.25).sqrt())
    s = dm.sigma_schedule(3)
    assert len(s) == 4 and float(s[0]) == pytest.approx(dm.SIGMA_MAX, rel=1e-5) \
        and float(s[2]) == pytest.approx(dm.SIGMA_MIN, rel=1e-5)
    assert float(s[-1]) == 0.0 and bool((s[:-1] > s[1:]).all())


def test_untrained_denoiser_returns_scaled_input():
    """The output layer starts at zero, so D(x; s) = c_skip(s) x before training."""
    m = dm.build(TINY)
    x = torch.randn(2, 3, 16, 16)
    s = torch.tensor([0.3, 2.0])
    d = dm.denoise(m, x, s, torch.zeros(2, 3, 3, 16, 16), torch.zeros(2, 3, 2))
    assert torch.allclose(d, dm.precond(s)[0][:, None, None, None] * x)


def test_training_step_makes_the_action_matter():
    m = dm.build(TINY)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    past, act, nxt = dm.sample_batch(_episodes(), np.random.default_rng(0), 4, TINY.context)
    assert past.shape == (4, 3, 128, 128, 3) and act.shape == (4, 3, 2) and nxt.shape == (4, 128, 128, 3)
    g = torch.Generator().manual_seed(0)
    for _ in range(3):
        loss = dm.loss_fn(m, past, act, nxt, generator=g)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert np.isfinite(loss.item())
    p = dm.preprocess(past[:1], TINY.img)
    x = torch.randn(1, 3, 16, 16)
    s = torch.tensor([1.0])
    with torch.no_grad():
        a = dm.denoise(m, x, s, p, torch.ones(1, 3, 2))
        b = dm.denoise(m, x, s, p, -torch.ones(1, 3, 2))
    assert float((a - b).abs().max()) > 0


def test_predictor_frames_and_deterministic_rollouts():
    wm = TinyDiamond()
    frames = np.random.default_rng(1).integers(0, 255, (2, 128, 128, 3), dtype=np.uint8)
    wm.reset(frames, np.zeros((1, 2), np.float32))
    a = [wm.step(np.array([0.5, -0.2])) for _ in range(3)]
    assert a[0].dtype == np.uint8 and a[0].shape == (128, 128, 3)
    wm.reset(frames, np.zeros((1, 2), np.float32))
    b = [wm.step(np.array([0.5, -0.2])) for _ in range(3)]
    assert all(np.array_equal(x, y) for x, y in zip(a, b))           # same start, same imagined episode
    assert wm.name == "diamond_16px_2step"


def test_sampler_reproduces_what_the_denoiser_predicts():
    wm = CopyLastDiamond()
    frames = np.random.default_rng(2).integers(0, 255, (2, 128, 128, 3), dtype=np.uint8)
    wm.reset(frames, np.zeros((1, 2), np.float32))
    for _ in range(3):
        out = wm.step(np.array([0.1, 0.1]))
        assert np.abs(out.astype(int) - frames[-1].astype(int)).max() <= 1


def test_passes_the_api_check():
    from modo_sim.bench.check import check

    rep = check(f"frames:{__name__}:CopyLastDiamond", episodes=2, steps=6)
    assert rep["ok"], rep["errors"]


def test_stopped_and_resumed_training_matches_one_run(tmp_path):
    data = _write(tmp_path, _episodes())
    kw = dict(batch=2, save_every=2, cfg=TINY, log=lambda *a: None)
    one = dm.train(data, tmp_path / "one", steps=4, **kw)
    dm.train(data, tmp_path / "two", steps=2, **kw)                  # stopped after 2 steps
    two = dm.train(data, tmp_path / "two", steps=4, **kw)            # resumed
    assert two["step"] == 4
    for k, v in one["model"].items():
        assert torch.equal(v, two["model"][k]), k


def test_adapter_loads_a_trained_checkpoint(tmp_path, monkeypatch):
    data = _write(tmp_path, _episodes())
    dm.train(data, tmp_path / "run", steps=2, batch=2, save_every=1, cfg=TINY, log=lambda *a: None)
    monkeypatch.setenv("MODO_DIAMOND_CKPT", str(tmp_path / "run" / "last.pt"))
    monkeypatch.setenv("MODO_DIAMOND_STEPS", "1")
    from modo_sim.bench.world_model_api import load_world_model

    wm = load_world_model("frames:benchmarks.external.diamond_modo:DiamondPredictor")
    assert not getattr(wm, "privileged", False)
    assert wm.name == "frames:diamond_16px_1step"
    assert wm.reset(np.zeros((2, 128, 128, 3), np.uint8), np.zeros((1, 2), np.float32)).shape == (2, 6)
    monkeypatch.delenv("MODO_DIAMOND_CKPT")
    with pytest.raises(RuntimeError, match="MODO_DIAMOND_CKPT"):
        dm.DiamondPredictor()

# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Latent JEPA-style world model (#475): tiny CPU training, resume, EMA target, API check."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from modo_sim.neural import latent_jepa as lj  # noqa: E402

TINY = lj.JEPAConfig(latent=8, width=4, hidden=16, rollout=2)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    from modo_sim.data import collect_episode

    d = tmp_path_factory.mktemp("jepa") / "data"
    for s in range(2):
        collect_episode(s, policy="random", max_steps=12, out_dir=d)
    return d


def test_downsample_shape_and_range():
    x = lj.downsample(np.full((2, 128, 128, 3), 255, np.uint8))
    assert x.shape == (2, 3, 64, 64) and np.allclose(x, 1.0)


def test_tiny_training_moves_encoder_and_ema_target(data, tmp_path):
    torch.manual_seed(0)
    m = lj.build(TINY)
    before_t = [p.clone() for p in m.target.parameters()]
    path = lj.train(data, tmp_path / "run", steps=3, batch=2, save_every=1, cfg=TINY, log=lambda *a: None)
    assert path is not None and path.exists()
    ck = lj.load_checkpoint(path)
    m2 = lj.build(TINY)
    m2.load_state_dict(ck["state_dict"])
    enc = dict(m2.encoder.named_parameters())
    tgt = dict(m2.target.named_parameters())
    assert all(not p.requires_grad for p in m2.target.parameters())
    assert any(not torch.equal(enc[k], tgt[k]) for k in enc)            # EMA lags the encoder
    assert any(not torch.equal(a, b) for a, b in zip(before_t, m2.target.parameters()))


def test_resume_matches_one_run(data, tmp_path):
    a = lj.train(data, tmp_path / "a", steps=4, batch=2, save_every=1, cfg=TINY, log=lambda *x: None)
    lj.train(data, tmp_path / "b", steps=2, batch=2, save_every=1, cfg=TINY, log=lambda *x: None)
    b = lj.train(data, tmp_path / "b", steps=4, batch=2, save_every=1, cfg=TINY, log=lambda *x: None)
    sa, sb = lj.load_checkpoint(a)["state_dict"], lj.load_checkpoint(b)["state_dict"]
    assert all(torch.allclose(sa[k], sb[k]) for k in sa)


def test_adapter_passes_the_api_check(data, tmp_path, monkeypatch):
    from modo_sim.bench.check import check

    path = lj.train(data, tmp_path / "run", steps=2, batch=2, save_every=1, cfg=TINY, log=lambda *a: None)
    monkeypatch.setenv(lj.CKPT_ENV, str(path))
    rep = check("modo_sim.neural.latent_jepa:LatentJEPAWorldModel", episodes=2, steps=6)
    assert rep["ok"], rep["errors"]
    monkeypatch.delenv(lj.CKPT_ENV)
    with pytest.raises(RuntimeError, match=lj.CKPT_ENV):
        lj.LatentJEPAWorldModel()

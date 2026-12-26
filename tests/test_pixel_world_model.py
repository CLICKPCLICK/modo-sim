# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Pixel-space world model (modo_sim/neural/pixel_world_model.py, issue #32), tiny CPU fixture."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from modo_sim.neural import pixel_world_model as pw  # noqa: E402

TINY = pw.PixelConfig(width=4, levels=2)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    from modo_sim.data import collect_episode

    d = tmp_path_factory.mktemp("pix") / "data"
    for s in range(2):
        collect_episode(s, policy="random", max_steps=14, out_dir=d)
    return d


def test_untrained_model_predicts_the_last_frame_exactly():
    torch.manual_seed(0)
    wm = pw.PixelWorldModel(model=pw.build(TINY))
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 255, (2, 128, 128, 3), dtype=np.uint8)
    wm.reset(frames, np.zeros((1, 2), np.float32))
    out = wm.step(np.array([0.7, -0.3]))
    assert out.dtype == np.uint8 and out.shape == (128, 128, 3)
    assert np.array_equal(out, frames[-1])           # zero-initialised residual: "nothing moves" before training


def test_action_changes_the_prediction_after_a_training_step(data):
    model = pw.build(TINY)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    eps = pw.load_episodes(data)
    fr, ac, nx = pw.sample_batch(eps, np.random.default_rng(0), 4, TINY.context)
    assert fr.shape == (4, 2, 128, 128, 3) and ac.shape == (4, 2) and nx.shape == (4, 128, 128, 3)
    for _ in range(3):
        loss = pw.loss_fn(model, fr, ac, nx)
        opt.zero_grad()
        loss.backward()
        opt.step()
    x = pw.to_tensor(fr[:1])
    with torch.no_grad():
        a = model(x, torch.tensor([[1.0, 0.0]]))
        b = model(x, torch.tensor([[-1.0, 0.0]]))
    assert float((a - b).abs().max()) > 0


def test_stopped_and_resumed_training_matches_one_run(data, tmp_path):
    kw = dict(batch=2, save_every=2, cfg=TINY, log=lambda *a: None)
    one = pw.train(data, tmp_path / "one", steps=4, **kw)
    assert pw.train(data, tmp_path / "two", steps=4, max_minutes=0, **kw) is None   # stopped after the first save
    two = pw.train(data, tmp_path / "two", steps=4, **kw)
    a, b = torch.load(one, weights_only=True), torch.load(two, weights_only=True)
    assert a["steps"] == b["steps"] == 4
    for k, v in a["state_dict"].items():
        assert torch.equal(v, b["state_dict"][k]), k


def test_frames_adapter_passes_the_api_check(data, tmp_path, monkeypatch):
    from modo_sim.bench.check import check

    path = pw.train(data, tmp_path / "run", steps=2, batch=2, save_every=1, cfg=TINY, log=lambda *a: None)
    monkeypatch.setenv("MODO_PIXEL_WM_CKPT", str(path))
    rep = check("frames:modo_sim.neural.pixel_world_model:PixelWorldModel", episodes=2, steps=6)
    assert rep["ok"], rep["errors"]
    monkeypatch.delenv("MODO_PIXEL_WM_CKPT")
    with pytest.raises(RuntimeError, match="MODO_PIXEL_WM_CKPT"):
        pw.PixelWorldModel()

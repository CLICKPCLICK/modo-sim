# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Small Dreamer-style RSSM baseline world model (issue #119), on a tiny CPU fixture."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from modo_sim.neural import rssm  # noqa: E402

TINY = rssm.RSSMConfig(depth=4, deter=16, stoch=4, hidden=16)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    """Two short random-play episodes of real rendered frames, in the rgb_state dataset layout."""
    from modo_sim.bench.fidelity import RandomPolicy, run_ground_truth

    root = tmp_path_factory.mktemp("data")
    (root / "chunk_000").mkdir()
    for k in range(2):
        states, frames, _, deltas, _ = run_ground_truth(RandomPolicy(), 200000 + k, 12, 2, True)
        n = min(len(states), len(frames))
        np.savez(root / "chunk_000" / f"episode_{k:06d}.npz", rgb=frames[:n], state=states[:n],
                 action=np.asarray(deltas[:n - 1], np.float32))
    return root


@pytest.fixture(scope="module")
def ckpt(dataset, tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    rssm.train(dataset, out, TINY, steps=4, batch=2, length=6, save_every=2, device="cpu", log=lambda m: None)
    return out / "last.pt"


def test_forward_shapes_and_unit_yaw():
    model = rssm.build_rssm(TINY)
    x = torch.rand(3, 5, 3, 64, 64) * 2 - 1
    feat, (pm, ps), (qm, qs) = model.observe(x, torch.zeros(3, 4, 2))
    assert feat.shape == (3, 5, TINY.deter + TINY.stoch) and pm.shape == qs.shape == (3, 5, TINY.stoch)
    assert model.decode(feat).shape == x.shape
    pose = model.pose(feat)
    assert pose.shape == (3, 5, 6)
    np.testing.assert_allclose(pose[..., 4:].norm(dim=-1).detach().numpy(), 1, atol=1e-5)
    assert float(rssm.kl_loss((pm, ps), (qm, qs), TINY)) >= TINY.free_nats - 1e-6


def test_training_step_and_resume(dataset, tmp_path):
    out = tmp_path / "r"
    a = rssm.train(dataset, out, TINY, steps=3, batch=2, length=6, save_every=1, device="cpu", log=lambda m: None)
    assert a["step"] == 3 and all(np.isfinite(x["loss"]) for x in a["losses"])
    b = rssm.train(dataset, out, TINY, steps=5, batch=2, length=6, save_every=1, device="cpu", log=lambda m: None)
    assert b["step"] == 5 and len(b["losses"]) == 2            # resumed at step 3
    # a run stopped at step 3 and resumed gives the same weights as one straight run
    c = tmp_path / "straight"
    rssm.train(dataset, c, TINY, steps=5, batch=2, length=6, save_every=1, device="cpu", log=lambda m: None)
    sa = torch.load(out / "last.pt", weights_only=False)["state_dict"]
    sb = torch.load(c / "last.pt", weights_only=False)["state_dict"]
    assert all(torch.allclose(sa[k], sb[k], atol=1e-6) for k in sa)


def test_window_starts_stay_inside_episodes():
    w = rssm.window_starts(np.array([0, 5, 7, 12]), 3)
    assert w.tolist() == [0, 1, 2, 7, 8, 9]


def test_adapter_single_matches_batch(ckpt, dataset):
    wm = rssm.RSSMWorldModel(ckpt)
    z = np.load(dataset / "chunk_000" / "episode_000000.npz")
    frames, acts = z["rgb"][:2], z["action"][:1]
    p0 = wm.reset(frames, acts)
    assert p0.shape == (2, 6)
    single = [wm.step(np.array([0.3, -0.2], np.float32)) for _ in range(3)]
    pb = wm.reset_batch(np.stack([frames, frames]), np.stack([acts, acts]))
    batch = [wm.step_batch(np.array([[0.3, -0.2], [-1, 1]], np.float32)) for _ in range(3)]
    np.testing.assert_allclose(pb[0], p0, atol=1e-5)
    np.testing.assert_allclose(np.stack([b[0] for b in batch]), np.stack(single), atol=1e-5)
    assert not np.allclose(batch[-1][0], batch[-1][1])          # the action changes the imagined pose


def test_passes_the_api_check(ckpt, monkeypatch):
    from modo_sim.bench.check import check

    monkeypatch.setenv("MODO_RSSM_CKPT", str(ckpt))
    rep = check("modo_sim.neural.rssm:RSSMWorldModel", episodes=2, steps=6)
    assert rep["ok"], rep["errors"]
    assert rep["checks"]["batch_parity"]["ok"] and rep["checks"]["determinism"]["ok"]


def test_needs_a_checkpoint(monkeypatch):
    monkeypatch.delenv("MODO_RSSM_CKPT", raising=False)
    with pytest.raises(RuntimeError, match="MODO_RSSM_CKPT"):
        rssm.RSSMWorldModel()

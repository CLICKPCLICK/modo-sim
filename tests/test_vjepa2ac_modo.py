# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""V-JEPA 2-AC adapter (benchmarks/external/vjepa2ac_modo.py, issue #259) with a stand-in encoder and predictor.

No download and no GPU: the stand-ins have the interfaces of the vjepa2 encoder (tubelets -> tokens) and of
``VisionTransformerPredictorAC`` (``forward(x, actions, states)``, ``action_encoder``, ``state_encoder``).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.external import vjepa2ac_modo as vj  # noqa: E402

D, GRID = 8, 4


class StandInEncoder(torch.nn.Module):
    """(B, 3, 2, 256, 256) -> (B, GRID*GRID, D) tokens."""

    embed_dim = D

    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Conv2d(3, D, 1)

    def forward(self, x):
        h = torch.nn.functional.adaptive_avg_pool2d(x.mean(2), GRID)
        return self.proj(h).flatten(2).transpose(1, 2)


class StandInPredictor(torch.nn.Module):
    """Frame-causal by construction: the output for step t depends on tokens, action and state of step t only."""

    def __init__(self):
        super().__init__()
        self.action_encoder = torch.nn.Linear(2, 16)
        self.state_encoder = torch.nn.Linear(2, 16)
        self.mix = torch.nn.Linear(D, D)
        self.cond = torch.nn.Linear(16, D)

    def forward(self, x, actions, states):
        B, TN, _ = x.shape
        T = actions.shape[1]
        c = self.cond(self.action_encoder(actions) + self.state_encoder(states))   # (B, T, D)
        return x + self.mix(x) + c.repeat_interleave(TN // T, 1)


def _episodes(n=3, T=31):
    rng = np.random.default_rng(0)
    out = []
    for _ in range(n):
        s = rng.normal(size=(T + 1, 11)).astype(np.float32) * 0.1
        out.append({"rgb": rng.integers(0, 255, (T + 1, 128, 128, 3), dtype=np.uint8), "state": s,
                    "action": rng.uniform(-1, 1, (T, 2)).astype(np.float32)})
    return out


@pytest.fixture()
def cache(tmp_path):
    d = tmp_path / "data" / "chunk_000"
    d.mkdir(parents=True)
    for i, e in enumerate(_episodes()):
        np.savez(d / f"episode_{i:06d}.npz", **e)
    torch.manual_seed(0)
    n = vj.encode_episodes(StandInEncoder(), tmp_path / "data", tmp_path / "cache", frameskip=5, log=lambda *a: None)
    assert n == 3
    return tmp_path / "cache"


def test_tubelets_and_chunking():
    x = vj.to_tubelets(np.zeros((3, 128, 128, 3), np.uint8))
    assert x.shape == (3, 3, 2, 256, 256) and torch.equal(x[:, :, 0], x[:, :, 1])
    ep = _episodes(1)[0]
    frames, acts, states, poses = vj.chunk_episode(ep["rgb"], ep["state"], ep["action"], 5)
    assert len(frames) == 7 and acts.shape == (6, 2) and states.shape == (7, 2) and poses.shape == (7, 6)
    np.testing.assert_allclose(acts[1], ep["action"][5:10].mean(0), rtol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(poses[:, 4:], axis=1), 1, atol=1e-6)
    np.testing.assert_array_equal(states, poses[:, :2])


def test_encode_cache_is_resumable(cache, tmp_path):
    first = sorted(p.stat().st_mtime_ns for p in cache.glob("episode_*.pt"))
    vj.encode_episodes(StandInEncoder(), tmp_path / "data", cache, frameskip=5, log=lambda *a: None)
    assert sorted(p.stat().st_mtime_ns for p in cache.glob("episode_*.pt")) == first      # nothing re-encoded
    e = vj.load_cache(cache)[0]
    assert e["tokens"].dtype == torch.float16 and e["tokens"].shape == (7, GRID * GRID, D)


def test_losses_are_finite_and_train(cache):
    eps = vj.load_cache(cache)
    tok, act, st, po = vj.sample_windows(eps, np.random.default_rng(0), 2, 3)
    assert tok.shape == (2, 4, GRID * GRID, D) and act.shape == (2, 3, 2) and po.shape == (2, 4, 6)
    pred, ro = StandInPredictor(), vj.readout_net(D, GRID)
    l_tf, l_ro, l_pose = vj.losses(pred, ro, tok, act, st, po, rollout=2)
    assert all(np.isfinite(float(v)) for v in (l_tf, l_ro, l_pose))
    (l_tf + l_ro + l_pose).backward()
    assert pred.action_encoder.weight.grad is not None and pred.state_encoder.weight.grad is not None


def test_stopped_and_resumed_training_matches_one_run(cache, tmp_path):
    kw = dict(batch=2, save_every=2, history=3, log=lambda *a: None)
    torch.manual_seed(0)
    one = vj.train(cache, tmp_path / "one", StandInPredictor(), {"grid": GRID}, steps=4, **kw)
    torch.manual_seed(0)
    vj.train(cache, tmp_path / "two", StandInPredictor(), {"grid": GRID}, steps=2, **kw)
    torch.manual_seed(0)
    two = vj.train(cache, tmp_path / "two", StandInPredictor(), {"grid": GRID}, steps=4, **kw)
    assert two["step"] == 4 and two["config"]["frameskip"] == 5 and two["config"]["dim"] == D
    for k, v in one["predictor"].items():
        assert torch.equal(v, two["predictor"][k]), k


class TinyVJepa2AC(vj.VJepa2AC):
    """The adapter on the stand-ins with fixed random weights."""

    def __init__(self, backend=None):
        if backend is None:
            torch.manual_seed(0)
            backend = vj.Backend(StandInEncoder(), StandInPredictor(), vj.readout_net(D, GRID),
                                 {"frameskip": 5, "history": 4})
        super().__init__(backend)


def test_adapter_chunks_actions_and_dead_reckons_the_pusher():
    wm = TinyVJepa2AC()
    p0 = wm.reset(np.zeros((1, 128, 128, 3), np.uint8), np.zeros((0, 2), np.float32))
    assert p0.shape == (1, 6)
    block = p0[0, 2:].copy()
    for i in range(4):
        p = wm.step(np.array([0.5, 0.0]))
        np.testing.assert_allclose(p[2:], block, atol=1e-6)               # block waits for the model step
        assert p[0] == pytest.approx(np.clip(p0[0, 0] + 0.01 * (i + 1), -0.305, 0.305), abs=1e-6)
    p = wm.step(np.array([0.5, 0.0]))                                     # fifth action: one model step
    assert len(wm.state["actions"]) == 1 and wm.state["tokens"].shape[1] == 2
    np.testing.assert_allclose(wm.state["actions"][0], [0.5, 0.0])
    assert np.linalg.norm(p[4:]) == pytest.approx(1, abs=1e-5)


def test_passes_the_api_check():
    from modo_sim.bench.check import check

    rep = check(f"{__name__}:TinyVJepa2AC", episodes=2, steps=12)
    assert rep["ok"], rep["errors"]


def test_missing_setup_gives_clear_errors(monkeypatch, tmp_path):
    monkeypatch.delenv("MODO_VJEPA2_REPO", raising=False)
    with pytest.raises(RuntimeError, match="MODO_VJEPA2_REPO"):
        vj.VJepa2AC().backend
    monkeypatch.setenv("MODO_VJEPA2_REPO", str(tmp_path))
    monkeypatch.delenv("MODO_VJEPA2AC_BUNDLE", raising=False)
    with pytest.raises(RuntimeError, match="MODO_VJEPA2AC_BUNDLE"):
        vj.VJepa2AC().backend
    with pytest.raises(RuntimeError, match="not a clone"):
        vj.load_vjepa2_ac(str(tmp_path))

# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""TD-MPC2-style latent world model on Modo data (benchmarks/external/tdmpc2_modo.py, issue #166).

CI has no TD-MPC2 checkout, so these tests write a stand-in ``common/layers.py`` with the same functions and
signatures (``enc``, ``mlp``, ``SimNorm``, ``ShiftAug``) into a temporary folder and load it the way the adapter
loads the real code.
"""
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.external import tdmpc2_modo as tm  # noqa: E402

STAND_IN = textwrap.dedent('''
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ShiftAug(nn.Module):
        def forward(self, x):
            n = x.shape[0]
            dx = torch.randint(-2, 3, (1,)).item()
            return torch.roll(x.float(), shifts=dx, dims=-1)

    class PixelPreprocess(nn.Module):
        def forward(self, x):
            return x.div(255.).sub(0.5)

    class SimNorm(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.dim = cfg.simnorm_dim
        def forward(self, x):
            shp = x.shape
            return F.softmax(x.view(*shp[:-1], -1, self.dim), dim=-1).view(*shp)

    def mlp(in_dim, mlp_dims, out_dim, act=None, dropout=0.):
        dims = [in_dim] + list(mlp_dims) + [out_dim]
        mods = []
        for i in range(len(dims) - 2):
            mods += [nn.Linear(dims[i], dims[i + 1]), nn.LayerNorm(dims[i + 1]), nn.Mish()]
        mods.append(nn.Linear(dims[-2], dims[-1]))
        if act:
            mods.append(act)
        return nn.Sequential(*mods)

    def enc(cfg, out={}):
        c = cfg.num_channels
        out["rgb"] = nn.Sequential(ShiftAug(), PixelPreprocess(), nn.Conv2d(cfg.obs_shape["rgb"][0], c, 7, stride=2),
                                   nn.ReLU(), nn.Conv2d(c, c, 5, stride=2), nn.ReLU(), nn.Conv2d(c, c, 3, stride=2),
                                   nn.ReLU(), nn.Conv2d(c, c, 3, stride=1), nn.Flatten(), SimNorm(cfg))
        return nn.ModuleDict(out)
''')
TINY = {"latent_dim": 64, "num_channels": 4, "simnorm_dim": 8, "mlp_dim": 32}


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    root = tmp_path_factory.mktemp("tdmpc2_stand_in")
    (root / "tdmpc2" / "common").mkdir(parents=True)
    (root / "tdmpc2" / "common" / "__init__.py").write_text("")
    (root / "tdmpc2" / "common" / "layers.py").write_text(STAND_IN)
    sys.modules.pop("common", None)
    sys.modules.pop("common.layers", None)
    return root


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    from modo_sim.bench.fidelity import RandomPolicy, run_ground_truth

    root = tmp_path_factory.mktemp("data")
    (root / "chunk_000").mkdir()
    for k in range(2):
        states, frames, _, deltas, _ = run_ground_truth(RandomPolicy(), 200000 + k, 10, 2, True)
        n = min(len(states), len(frames))
        np.savez(root / "chunk_000" / f"episode_{k:06d}.npz", rgb=frames[:n], state=states[:n],
                 action=np.asarray(deltas[:n - 1], np.float32))
    return root


@pytest.fixture(scope="module")
def ckpt(repo, dataset, tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    tm.train(repo, dataset, out, steps=3, batch=2, save_every=1, device="cpu", log=lambda m: None, **TINY)
    return out / "last.pt"


def test_layers_load_from_a_checkout_and_shapes(repo):
    layers = tm.tdmpc2_layers(repo)
    model = tm.build(layers, {**tm.DEFAULTS, **TINY})
    obs = torch.rand(3, 6, 64, 64) * 255
    z = tm.encode(model, layers, obs, train=False)
    assert z.shape == (3, 64)
    np.testing.assert_allclose(z.view(3, -1, 8).sum(-1).detach().numpy(), 1, atol=1e-5)   # SimNorm groups
    torch.testing.assert_close(tm.encode(model, layers, obs, False), z)                     # no shift when scored
    pose = tm.read_pose(model, z)
    assert pose.shape == (3, 6)
    np.testing.assert_allclose(pose[:, 4:].norm(dim=-1).detach().numpy(), 1, atol=1e-5)
    with pytest.raises(FileNotFoundError):
        tm.tdmpc2_layers(repo / "nothing")


def test_training_losses_and_resume(repo, dataset, tmp_path):
    a = tm.train(repo, dataset, tmp_path / "r", steps=2, batch=2, save_every=1, device="cpu", log=lambda m: None,
                 **TINY)
    assert a["step"] == 2 and all(np.isfinite(h["consistency"]) and np.isfinite(h["pose"]) for h in a["losses"])
    b = tm.train(repo, dataset, tmp_path / "r", steps=4, batch=2, save_every=1, device="cpu", log=lambda m: None)
    assert b["step"] == 4 and len(b["losses"]) == 2                     # resumed, with the saved settings
    from modo_sim.checkpoints import trusted_resume_load

    st = trusted_resume_load(tmp_path / "r" / "last.pt")
    assert st["config"]["latent_dim"] == 64 and st["tdmpc2_commit"] == tm.TDMPC2_COMMIT
    # a run stopped at step 2 and resumed gives the same weights as one straight run
    tm.train(repo, dataset, tmp_path / "straight", steps=4, batch=2, save_every=1, device="cpu", log=lambda m: None,
             **TINY)
    sa, sb = st["state_dict"], trusted_resume_load(tmp_path / "straight" / "last.pt")["state_dict"]
    assert all(torch.allclose(sa[k], sb[k], atol=1e-6) for k in sa)


def test_adapter_single_matches_batch(repo, ckpt, dataset):
    wm = tm.TDMPC2Modo(ckpt, repo)
    z = np.load(dataset / "chunk_000" / "episode_000000.npz")
    frames, acts = z["rgb"][:2], z["action"][:1]
    p0 = wm.reset(frames, acts)
    single = [wm.step(np.array([0.5, -0.5], np.float32)) for _ in range(3)]
    pb = wm.reset_batch(np.stack([frames, frames]), np.stack([acts, acts]))
    batch = [wm.step_batch(np.array([[0.5, -0.5], [-1.0, 1.0]], np.float32)) for _ in range(3)]
    assert p0.shape == (2, 6)
    np.testing.assert_allclose(pb[0], p0, atol=1e-5)
    np.testing.assert_allclose(np.stack([x[0] for x in batch]), np.stack(single), atol=1e-5)


def test_passes_the_api_check(repo, ckpt, monkeypatch):
    from modo_sim.bench.check import check

    monkeypatch.setenv("MODO_TDMPC2_CKPT", str(ckpt))
    monkeypatch.setenv("MODO_TDMPC2_REPO", str(repo))
    rep = check("benchmarks.external.tdmpc2_modo:TDMPC2Modo", episodes=2, steps=6)
    assert rep["ok"], rep["errors"]
    assert rep["checks"]["batch_parity"]["ok"] and rep["checks"]["determinism"]["ok"]


def test_needs_checkpoint_and_repo(monkeypatch):
    monkeypatch.delenv("MODO_TDMPC2_CKPT", raising=False)
    with pytest.raises(RuntimeError, match="MODO_TDMPC2_CKPT"):
        tm.TDMPC2Modo()
